//! Proof-carrying Lean 4 `bv_decide` / `omega` / `grind` certificate exporter for Track-A `O_SMT` (Phase 7.4).

use crate::ast::*;
use crate::core_term::*;
use crate::eval::*;
use crate::oracles::smt::{encode_smt_query, is_prop_syntax};
use std::collections::BTreeMap;

/// Proof-carrying certificate artifacts exported from an `O_SMT` UNSAT obligation (Phase 7.4).
#[derive(Debug, Clone)]
pub struct TrackACertificate {
    /// Canonical SMT-LIB2 script whose negated formula was proved UNSAT.
    pub smt_script: String,
    /// Self-contained Lean 4 theorem (`bv_decide` / `omega` / `grind`) certifying the obligation
    /// with 0 external axioms (CaDiCaL LRAT kernel check for BV goals).
    pub lean_module: Option<String>,
}


// ============================================================================
// Phase 7.4: Proof-Carrying Lean 4 `bv_decide` / `omega` / `grind` Exporter
// ============================================================================

struct LeanCertEncoder<'a> {
    ev: EvalCtx<'a>,
    binders: Vec<(String, String)>,
    hyps: Vec<String>,
    node_count: usize,
    next_tmp: usize,
    uses_bv: bool,
    uses_arith: bool,
    ctx_vars: BTreeMap<usize, (FType, Vec<String>)>,
    local_vars: Vec<(FType, Vec<String>)>,
}

impl<'a> LeanCertEncoder<'a> {
    fn new(
        lemmas: &'a BTreeMap<usize, Binding>,
        slots: &'a BTreeMap<usize, Binding>,
        ctx_types: &'a [CoreTerm],
    ) -> Self {
        Self {
            ev: EvalCtx::new(lemmas, slots, ctx_types, MAX_NBE_STEPS),
            binders: Vec::new(),
            hyps: Vec::new(),
            node_count: 0,
            next_tmp: 0,
            uses_bv: false,
            uses_arith: false,
            ctx_vars: BTreeMap::new(),
            local_vars: Vec::new(),
        }
    }

    #[inline]
    fn bump_node(&mut self) -> Result<(), ErrCode> {
        self.node_count += 1;
        if self.node_count > MAX_SMT_NODES {
            Err(ErrCode::Fuel)
        } else {
            Ok(())
        }
    }

    fn fresh_name(&mut self, prefix: &str) -> String {
        let id = self.next_tmp;
        self.next_tmp += 1;
        format!("{}_{}", prefix, id)
    }

    fn lean_type(&mut self, ft: &FType) -> String {
        match ft {
            FType::Bool => "Bool".to_string(),
            FType::Nat => {
                self.uses_arith = true;
                "Nat".to_string()
            }
            FType::Int => {
                self.uses_arith = true;
                "Int".to_string()
            }
            FType::Bv(w) => {
                self.uses_bv = true;
                format!("BitVec {}", w)
            }
            FType::Sig(_, _) => unreachable!("must flatten before lean_type"),
        }
    }

    fn declare_ftype_binders(&mut self, prefix: &str, ft: &FType) -> Result<Vec<String>, ErrCode> {
        ft.check_arity()?;
        let flat = ft.flatten();
        let mut names = Vec::with_capacity(flat.len());
        for (i, leaf) in flat.into_iter().enumerate() {
            let name = format!("{}_{}", prefix, i);
            let ty = self.lean_type(&leaf);
            self.binders.push((name.clone(), ty));
            names.push(name);
        }
        Ok(names)
    }

    fn whnf_sharing(&mut self, t: &CoreTerm) -> Result<CoreTerm, ErrCode> {
        let mut cur = t.clone();
        loop {
            match cur {
                CoreTerm::Slot(k) => {
                    if let Some(def) = self.ev.lookup_slot_def(k).cloned() {
                        self.ev.tick()?;
                        cur = def;
                    } else {
                        return Ok(CoreTerm::Slot(k));
                    }
                }
                CoreTerm::Lemma(k) => {
                    if let Some(def) = self.ev.lookup_lemma_def(k).cloned() {
                        self.ev.tick()?;
                        cur = def;
                    } else {
                        return Ok(CoreTerm::Lemma(k));
                    }
                }
                CoreTerm::App(f, a) => {
                    let fw = self.whnf_sharing(&f)?;
                    match fw {
                        CoreTerm::Lam(_, body) => {
                            self.ev.tick()?;
                            cur = body.subst_loc_and_pop(&a);
                        }
                        CoreTerm::Run(ta, tb, c, None) => {
                            self.ev.tick()?;
                            cur = CoreTerm::Run(ta, tb, c, Some(a));
                        }
                        other => return Ok(CoreTerm::App(Box::new(other), a)),
                    }
                }
                CoreTerm::Fst(p) => {
                    let pw = self.whnf_sharing(&p)?;
                    if let CoreTerm::Pair(a, _) = pw {
                        self.ev.tick()?;
                        cur = *a;
                    } else {
                        return Ok(CoreTerm::Fst(Box::new(pw)));
                    }
                }
                CoreTerm::Snd(p) => {
                    let pw = self.whnf_sharing(&p)?;
                    if let CoreTerm::Pair(_, b) = pw {
                        self.ev.tick()?;
                        cur = *b;
                    } else {
                        return Ok(CoreTerm::Snd(Box::new(pw)));
                    }
                }
                other => return Ok(other),
            }
        }
    }

    fn infer_val_ftype(&mut self, t: &CoreTerm) -> Result<FType, ErrCode> {
        let tw = self.whnf_sharing(t)?;
        match tw {
            CoreTerm::BoolLit(_) | CoreTerm::Eqb(_, _, _) => Ok(FType::Bool),
            CoreTerm::NatLit(_) | CoreTerm::Succ(_) | CoreTerm::Cost(_, _, _) => Ok(FType::Nat),
            CoreTerm::IntLit(_) | CoreTerm::Ipos(_) | CoreTerm::Ineg(_) => Ok(FType::Int),
            CoreTerm::BvLit(w, _) => Ok(FType::Bv(w)),
            CoreTerm::Bnot(c, _) => Ok(c.to_ftype()),
            CoreTerm::BinOp(op, c, _, _) => {
                if op.is_bool_result() { Ok(FType::Bool) } else { Ok(c.to_ftype()) }
            }
            CoreTerm::Zext(_, wo, _) | CoreTerm::Sext(_, wo, _) => Ok(FType::Bv(wo)),
            CoreTerm::Extract(_, hi, lo, _) => Ok(FType::Bv(hi - lo + 1)),
            CoreTerm::BvConcat(w1, w2, _, _) => Ok(FType::Bv(w1 + w2)),
            CoreTerm::Ctx(j) => {
                if let Some((ft, _)) = self.ctx_vars.get(&j) {
                    Ok(ft.clone())
                } else {
                    let cty = self.ev.ctx_types.get(j).ok_or(ErrCode::Type)?.clone();
                    FType::from_core(&self.ev.whnf(&cty)?).ok_or(ErrCode::Unsup)
                }
            }
            CoreTerm::Loc(k) => {
                let idx = self.local_vars.len().checked_sub(1 + k).ok_or(ErrCode::Type)?;
                Ok(self.local_vars[idx].0.clone())
            }
            CoreTerm::Pair(a, b) => Ok(FType::Sig(
                Box::new(self.infer_val_ftype(&a)?),
                Box::new(self.infer_val_ftype(&b)?),
            )),
            CoreTerm::Fst(p) => match self.infer_val_ftype(&p)? {
                FType::Sig(ta, _) => Ok(*ta),
                _ => Err(ErrCode::Type),
            },
            CoreTerm::Snd(p) => match self.infer_val_ftype(&p)? {
                FType::Sig(_, tb) => Ok(*tb),
                _ => Err(ErrCode::Type),
            },
            CoreTerm::Ite(_, a, _) => self.infer_val_ftype(&a),
            CoreTerm::Let(ty, def, body) => {
                let ty_w = self.ev.whnf(&ty)?;
                if let Some(ft) = FType::from_core(&ty_w) {
                    self.local_vars.push((ft, Vec::new()));
                    let res = self.infer_val_ftype(&body);
                    self.local_vars.pop();
                    res
                } else {
                    self.infer_val_ftype(&body.subst_loc_and_pop(&def))
                }
            }
            CoreTerm::Run(_, tb, _, Some(_)) => Ok(tb),
            _ => Err(ErrCode::Unsup),
        }
    }

    fn encode_prop(&mut self, p: &CoreTerm) -> Result<String, ErrCode> {
        self.bump_node()?;
        let pw = self.whnf_sharing(p)?;
        match pw {
            CoreTerm::Top => Ok("True".to_string()),
            CoreTerm::Bot => Ok("False".to_string()),
            CoreTerm::And(a, b) => Ok(format!("({} ∧ {})", self.encode_prop(&a)?, self.encode_prop(&b)?)),
            CoreTerm::Or(a, b) => Ok(format!("({} ∨ {})", self.encode_prop(&a)?, self.encode_prop(&b)?)),
            CoreTerm::Not(a) => Ok(format!("(¬ {})", self.encode_prop(&a)?)),
            CoreTerm::Iff(a, b) => Ok(format!("({} ↔ {})", self.encode_prop(&a)?, self.encode_prop(&b)?)),
            CoreTerm::Eqv(a, b, f, g) => {
                let f_s = f.shift(1, 0);
                let g_s = g.shift(1, 0);
                let b_s = b.shift(1, 0);
                let lhs = CoreTerm::App(Box::new(f_s), Box::new(CoreTerm::Loc(0)));
                let rhs = CoreTerm::App(Box::new(g_s), Box::new(CoreTerm::Loc(0)));
                let expanded = CoreTerm::Pi(a, Box::new(CoreTerm::Eq(Box::new(b_s), Box::new(lhs), Box::new(rhs))));
                self.encode_prop(&expanded)
            }
            CoreTerm::Pi(dom, cod) => {
                let dom_w = self.ev.whnf(&dom)?;
                if !cod.has_free_loc(0) {
                    let cod_u = cod.unshift(1, 0);
                    if is_prop_syntax(&dom_w) {
                        return Ok(format!("({} → {})", self.encode_prop(&dom_w)?, self.encode_prop(&cod_u)?));
                    }
                    let ft = FType::from_core(&dom_w).ok_or(ErrCode::Unsup)?;
                    ft.check_arity()?;
                    return self.encode_prop(&cod_u);
                }
                let ft = FType::from_core(&dom_w).ok_or(ErrCode::Unsup)?;
                ft.check_arity()?;
                let flat = ft.flatten();
                let mut binders = Vec::with_capacity(flat.len());
                let mut names = Vec::with_capacity(flat.len());
                for leaf in &flat {
                    let v = self.fresh_name("q");
                    let ty = self.lean_type(leaf);
                    binders.push(format!("({} : {})", v, ty));
                    names.push(v);
                }
                self.local_vars.push((ft, names));
                let body_s = self.encode_prop(&cod);
                self.local_vars.pop();
                Ok(format!("(∀ {}, {})", binders.join(" "), body_s?))
            }
            CoreTerm::Let(ty, def, body) => {
                let ty_w = self.ev.whnf(&ty)?;
                if let Some(ft) = FType::from_core(&ty_w) {
                    ft.check_arity()?;
                    let def_leaves = self.encode_val(&def, &ft)?;
                    let mut bindings = Vec::with_capacity(def_leaves.len());
                    let mut names = Vec::with_capacity(def_leaves.len());
                    for expr in def_leaves {
                        let v = self.fresh_name("lt");
                        bindings.push((v.clone(), expr));
                        names.push(v);
                    }
                    self.local_vars.push((ft, names));
                    let body_s = self.encode_prop(&body);
                    self.local_vars.pop();
                    Ok(wrap_lean_lets(&bindings, body_s?))
                } else {
                    self.encode_prop(&body.subst_loc_and_pop(&def))
                }
            }
            CoreTerm::Ite(c, th, el) => {
                let sc = self.encode_scalar(&c, &FType::Bool)?;
                let st = self.encode_prop(&th)?;
                let se = self.encode_prop(&el)?;
                Ok(format!("(if {} = true then {} else {})", sc, st, se))
            }
            CoreTerm::Eq(ty, lhs, rhs) => {
                let tw = self.ev.whnf(&ty)?;
                let ft = FType::from_core(&tw).ok_or(ErrCode::Unsup)?;
                ft.check_arity()?;
                let lv = self.encode_val(&lhs, &ft)?;
                let rv = self.encode_val(&rhs, &ft)?;
                if lv.len() == 1 {
                    Ok(format!("({} = {})", lv[0], rv[0]))
                } else {
                    let eqs: Vec<String> = lv.iter().zip(rv.iter()).map(|(a, b)| format!("({} = {})", a, b)).collect();
                    Ok(format!("({})", eqs.join(" ∧ ")))
                }
            }
            CoreTerm::CmpProp(op, carrier, x, y) => {
                let ft = carrier.to_ftype();
                let sx = self.encode_scalar(&x, &ft)?;
                let sy = self.encode_scalar(&y, &ft)?;
                match (op, carrier) {
                    (CmpPropOp::Lt, Carrier::Nat | Carrier::Int) => {
                        self.uses_arith = true;
                        Ok(format!("({} < {})", sx, sy))
                    }
                    (CmpPropOp::Le, Carrier::Nat | Carrier::Int) => {
                        self.uses_arith = true;
                        Ok(format!("({} ≤ {})", sx, sy))
                    }
                    (CmpPropOp::Lt, Carrier::Bv(_)) => {
                        self.uses_bv = true;
                        Ok(format!("(BitVec.ult {} {} = true)", sx, sy))
                    }
                    (CmpPropOp::Le, Carrier::Bv(_)) => {
                        self.uses_bv = true;
                        Ok(format!("(BitVec.ule {} {} = true)", sx, sy))
                    }
                    (CmpPropOp::SLt, Carrier::Bv(_)) => {
                        self.uses_bv = true;
                        Ok(format!("(BitVec.slt {} {} = true)", sx, sy))
                    }
                    (CmpPropOp::SLe, Carrier::Bv(_)) => {
                        self.uses_bv = true;
                        Ok(format!("(BitVec.sle {} {} = true)", sx, sy))
                    }
                    _ => Err(ErrCode::Type),
                }
            }
            _ => Err(ErrCode::Unsup),
        }
    }

    fn encode_scalar(&mut self, t: &CoreTerm, expected: &FType) -> Result<String, ErrCode> {
        let mut leaves = self.encode_val(t, expected)?;
        if leaves.len() != 1 {
            return Err(ErrCode::Type);
        }
        Ok(leaves.pop().unwrap())
    }

    fn encode_val(&mut self, t: &CoreTerm, expected: &FType) -> Result<Vec<String>, ErrCode> {
        self.bump_node()?;
        let tw = self.whnf_sharing(t)?;
        match tw {
            CoreTerm::BoolLit(true) => Ok(vec!["true".to_string()]),
            CoreTerm::BoolLit(false) => Ok(vec!["false".to_string()]),
            CoreTerm::NatLit(n) => {
                self.uses_arith = true;
                Ok(vec![format!("({} : Nat)", n)])
            }
            CoreTerm::IntLit(n) => {
                self.uses_arith = true;
                Ok(vec![format!("({} : Int)", n)])
            }
            CoreTerm::BvLit(w, v) => {
                self.uses_bv = true;
                Ok(vec![format!("(BitVec.ofNat {} {})", w, v)])
            }
            CoreTerm::Ctx(j) => {
                if let Some((_, names)) = self.ctx_vars.get(&j) {
                    Ok(names.clone())
                } else {
                    Err(ErrCode::Unsup)
                }
            }
            CoreTerm::Loc(k) => {
                let idx = self.local_vars.len().checked_sub(1 + k).ok_or(ErrCode::Type)?;
                Ok(self.local_vars[idx].1.clone())
            }
            CoreTerm::Succ(a) => {
                self.uses_arith = true;
                let sa = self.encode_scalar(&a, &FType::Nat)?;
                Ok(vec![format!("({} + 1)", sa)])
            }
            CoreTerm::Ipos(a) => {
                self.uses_arith = true;
                let sa = self.encode_scalar(&a, &FType::Nat)?;
                Ok(vec![format!("(Int.ofNat {})", sa)])
            }
            CoreTerm::Ineg(a) => {
                self.uses_arith = true;
                let sa = self.encode_scalar(&a, &FType::Nat)?;
                Ok(vec![format!("(Int.negSucc {})", sa)])
            }
            CoreTerm::Pair(a, b) => {
                let FType::Sig(ta, tb) = expected else { return Err(ErrCode::Type); };
                let mut va = self.encode_val(&a, ta)?;
                let vb = self.encode_val(&b, tb)?;
                va.extend(vb);
                Ok(va)
            }
            CoreTerm::Fst(p) => {
                let pt = self.infer_val_ftype(&p)?;
                let FType::Sig(ta, _) = pt.clone() else { return Err(ErrCode::Type); };
                let all = self.encode_val(&p, &pt)?;
                Ok(all[..ta.arity()].to_vec())
            }
            CoreTerm::Snd(p) => {
                let pt = self.infer_val_ftype(&p)?;
                let FType::Sig(ta, _) = pt.clone() else { return Err(ErrCode::Type); };
                let all = self.encode_val(&p, &pt)?;
                Ok(all[ta.arity()..].to_vec())
            }
            CoreTerm::Ite(c, th, el) => {
                let sc = self.encode_scalar(&c, &FType::Bool)?;
                let vt = self.encode_val(&th, expected)?;
                let ve = self.encode_val(&el, expected)?;
                Ok(vt
                    .iter()
                    .zip(ve.iter())
                    .map(|(a, b)| format!("(if {} then {} else {})", sc, a, b))
                    .collect())
            }
            CoreTerm::Let(ty, def, body) => {
                let ty_w = self.ev.whnf(&ty)?;
                if let Some(ft) = FType::from_core(&ty_w) {
                    ft.check_arity()?;
                    let def_leaves = self.encode_val(&def, &ft)?;
                    let mut bindings = Vec::with_capacity(def_leaves.len());
                    let mut names = Vec::with_capacity(def_leaves.len());
                    for expr in def_leaves {
                        let v = self.fresh_name("lv");
                        bindings.push((v.clone(), expr));
                        names.push(v);
                    }
                    self.local_vars.push((ft, names));
                    let res = self.encode_val(&body, expected);
                    self.local_vars.pop();
                    Ok(res?.into_iter().map(|r| wrap_lean_lets(&bindings, r)).collect())
                } else {
                    self.encode_val(&body.subst_loc_and_pop(&def), expected)
                }
            }
            CoreTerm::Bnot(carrier, x) => {
                let sx = self.encode_scalar(&x, &carrier.to_ftype())?;
                match carrier {
                    Carrier::Bool => Ok(vec![format!("(!{})", sx)]),
                    Carrier::Bv(_) => {
                        self.uses_bv = true;
                        Ok(vec![format!("(~~~{})", sx)])
                    }
                    _ => Err(ErrCode::Type),
                }
            }
            CoreTerm::Zext(wi, wo, x) => {
                self.uses_bv = true;
                let sx = self.encode_scalar(&x, &FType::Bv(wi))?;
                if wo == wi {
                    Ok(vec![sx])
                } else {
                    Ok(vec![format!("(BitVec.zeroExtend {} {})", wo, sx)])
                }
            }
            CoreTerm::Sext(wi, wo, x) => {
                self.uses_bv = true;
                let sx = self.encode_scalar(&x, &FType::Bv(wi))?;
                if wo == wi {
                    Ok(vec![sx])
                } else {
                    Ok(vec![format!("(BitVec.signExtend {} {})", wo, sx)])
                }
            }
            CoreTerm::Extract(wi, hi, lo, x) => {
                self.uses_bv = true;
                let sx = self.encode_scalar(&x, &FType::Bv(wi))?;
                Ok(vec![format!("(BitVec.extractLsb' {} {} {})", lo, hi - lo + 1, sx)])
            }
            CoreTerm::BvConcat(w1, w2, a, b) => {
                self.uses_bv = true;
                let sa = self.encode_scalar(&a, &FType::Bv(w1))?;
                let sb = self.encode_scalar(&b, &FType::Bv(w2))?;
                Ok(vec![format!("({} ++ {})", sa, sb)])
            }
            CoreTerm::BinOp(op, carrier, a, b) => {
                let ft = carrier.to_ftype();
                let sa = self.encode_scalar(&a, &ft)?;
                let sb = self.encode_scalar(&b, &ft)?;
                Ok(vec![self.encode_binop_lean(op, carrier, &sa, &sb)?])
            }
            CoreTerm::Eqb(ty, a, b) => {
                let tw = self.ev.whnf(&ty)?;
                let ft = FType::from_core(&tw).ok_or(ErrCode::Unsup)?;
                ft.check_arity()?;
                let la = self.encode_val(&a, &ft)?;
                let lb = self.encode_val(&b, &ft)?;
                if la.len() == 1 {
                    Ok(vec![format!("({} == {})", la[0], lb[0])])
                } else {
                    let eqs: Vec<String> = la.iter().zip(lb.iter()).map(|(x, y)| format!("({} == {})", x, y)).collect();
                    Ok(vec![format!("({})", eqs.join(" && "))])
                }
            }
            CoreTerm::Run(ta, _tb, c, Some(x)) => {
                let cw = self.whnf_sharing(&c)?;
                match cw {
                    CoreTerm::CodeExpr(ref code) => {
                        let x_leaves = self.encode_val(&x, &ta)?;
                        self.encode_code_dag(code, &ta, &x_leaves)
                    }
                    CoreTerm::Ite(cond, c1, c2) => {
                        let dist = CoreTerm::Ite(
                            cond,
                            Box::new(CoreTerm::Run(ta.clone(), _tb.clone(), c1, Some(x.clone()))),
                            Box::new(CoreTerm::Run(ta, _tb, c2, Some(x))),
                        );
                        self.encode_val(&dist, expected)
                    }
                    _ => Err(ErrCode::Unsup),
                }
            }
            CoreTerm::Cost(ta, tb, c) => {
                let cw = self.ev.whnf(&CoreTerm::Cost(ta, tb, c))?;
                if matches!(cw, CoreTerm::Cost(_, _, _)) {
                    Err(ErrCode::Unsup)
                } else {
                    self.encode_val(&cw, &FType::Nat)
                }
            }
            _ => Err(ErrCode::Unsup),
        }
    }

    fn encode_code_dag(
        &mut self,
        code: &CoreCode,
        in_ty: &FType,
        in_leaves: &[String],
    ) -> Result<Vec<String>, ErrCode> {
        let mut let_bindings: Vec<(String, String)> = Vec::new();
        let mut init_names = Vec::with_capacity(in_leaves.len());
        for expr in in_leaves {
            let v = self.fresh_name("ci");
            let_bindings.push((v.clone(), expr.clone()));
            init_names.push(v);
        }
        let mut delta: Vec<(FType, Vec<String>)> = vec![(in_ty.clone(), init_names)];
        let out_exprs = self.encode_code_node(code, &mut delta, &mut let_bindings)?;
        if let_bindings.is_empty() {
            return Ok(out_exprs);
        }
        Ok(out_exprs
            .into_iter()
            .map(|leaf| wrap_lean_lets(&let_bindings, leaf))
            .collect())
    }

    fn encode_code_node(
        &mut self,
        code: &CoreCode,
        delta: &mut Vec<(FType, Vec<String>)>,
        bindings: &mut Vec<(String, String)>,
    ) -> Result<Vec<String>, ErrCode> {
        self.bump_node()?;
        match code {
            CoreCode::Var(k) => delta.get(*k).map(|(_, v)| v.clone()).ok_or(ErrCode::Type),
            CoreCode::Const(v) => Ok(vec![match v {
                ScalarVal::Bool(true) => "true".to_string(),
                ScalarVal::Bool(false) => "false".to_string(),
                ScalarVal::Nat(n) => {
                    self.uses_arith = true;
                    format!("({} : Nat)", n)
                }
                ScalarVal::Int(n) => {
                    self.uses_arith = true;
                    format!("({} : Int)", n)
                }
                ScalarVal::Bv(w, x) => {
                    self.uses_bv = true;
                    format!("(BitVec.ofNat {} {})", w, x)
                }
            }]),
            CoreCode::Let(e1, e2) => {
                let t1 = self.code_type(e1, delta)?;
                let v1 = self.encode_code_node(e1, delta, bindings)?;
                let mut names = Vec::with_capacity(v1.len());
                for expr in v1 {
                    let v = self.fresh_name("cl");
                    bindings.push((v.clone(), expr));
                    names.push(v);
                }
                delta.push((t1, names));
                let res = self.encode_code_node(e2, delta, bindings);
                delta.pop();
                res
            }
            CoreCode::Zext(wi, wo, e) => {
                self.uses_bv = true;
                let v = self.encode_code_node(e, delta, bindings)?;
                if wo == wi {
                    Ok(v)
                } else {
                    Ok(vec![format!("(BitVec.zeroExtend {} {})", wo, v[0])])
                }
            }
            CoreCode::Sext(wi, wo, e) => {
                self.uses_bv = true;
                let v = self.encode_code_node(e, delta, bindings)?;
                if wo == wi {
                    Ok(v)
                } else {
                    Ok(vec![format!("(BitVec.signExtend {} {})", wo, v[0])])
                }
            }
            CoreCode::Extract(_, hi, lo, e) => {
                self.uses_bv = true;
                let v = self.encode_code_node(e, delta, bindings)?;
                Ok(vec![format!("(BitVec.extractLsb' {} {} {})", lo, hi - lo + 1, v[0])])
            }
            CoreCode::Concat(_, _, a, b) => {
                self.uses_bv = true;
                let va = self.encode_code_node(a, delta, bindings)?;
                let vb = self.encode_code_node(b, delta, bindings)?;
                Ok(vec![format!("({} ++ {})", va[0], vb[0])])
            }
            CoreCode::Bnot(c, e) => {
                let v = self.encode_code_node(e, delta, bindings)?;
                match c {
                    Carrier::Bool => Ok(vec![format!("(!{})", v[0])]),
                    Carrier::Bv(_) => {
                        self.uses_bv = true;
                        Ok(vec![format!("(~~~{})", v[0])])
                    }
                    _ => Err(ErrCode::Type),
                }
            }
            CoreCode::Fst(e) => {
                let te = self.code_type(e, delta)?;
                let FType::Sig(ta, _) = te else { return Err(ErrCode::Type); };
                let v = self.encode_code_node(e, delta, bindings)?;
                Ok(v[..ta.arity()].to_vec())
            }
            CoreCode::Snd(e) => {
                let te = self.code_type(e, delta)?;
                let FType::Sig(ta, _) = te else { return Err(ErrCode::Type); };
                let v = self.encode_code_node(e, delta, bindings)?;
                Ok(v[ta.arity()..].to_vec())
            }
            CoreCode::Pair(a, b) => {
                let mut va = self.encode_code_node(a, delta, bindings)?;
                let vb = self.encode_code_node(b, delta, bindings)?;
                va.extend(vb);
                Ok(va)
            }
            CoreCode::BinOp(op, carrier, a, b) => {
                let va = self.encode_code_node(a, delta, bindings)?;
                let vb = self.encode_code_node(b, delta, bindings)?;
                Ok(vec![self.encode_binop_lean(*op, *carrier, &va[0], &vb[0])?])
            }
            CoreCode::Eqb(_, a, b) => {
                let va = self.encode_code_node(a, delta, bindings)?;
                let vb = self.encode_code_node(b, delta, bindings)?;
                if va.len() == 1 {
                    Ok(vec![format!("({} == {})", va[0], vb[0])])
                } else {
                    let eqs: Vec<String> = va.iter().zip(vb.iter()).map(|(x, y)| format!("({} == {})", x, y)).collect();
                    Ok(vec![format!("({})", eqs.join(" && "))])
                }
            }
            CoreCode::Ite(_, c, a, b) => {
                let vc = self.encode_code_node(c, delta, bindings)?;
                let c_name = self.fresh_name("cc");
                bindings.push((c_name.clone(), vc[0].clone()));
                let va = self.encode_code_node(a, delta, bindings)?;
                let vb = self.encode_code_node(b, delta, bindings)?;
                Ok(va
                    .iter()
                    .zip(vb.iter())
                    .map(|(x, y)| format!("(if {} then {} else {})", c_name, x, y))
                    .collect())
            }
            CoreCode::App(t1, _t2, f, e) => {
                let ve = self.encode_code_node(e, delta, bindings)?;
                let fw = self.whnf_sharing(f)?;
                match fw {
                    CoreTerm::CodeExpr(ref sub_code) => {
                        let mut arg_names = Vec::with_capacity(ve.len());
                        for expr in ve {
                            let v = self.fresh_name("ca");
                            bindings.push((v.clone(), expr));
                            arg_names.push(v);
                        }
                        let mut sub_delta = vec![(t1.clone(), arg_names)];
                        let sub_out = self.encode_code_node(sub_code, &mut sub_delta, bindings)?;
                        let mut out_names = Vec::with_capacity(sub_out.len());
                        for expr in sub_out {
                            let v = self.fresh_name("cr");
                            bindings.push((v.clone(), expr));
                            out_names.push(v);
                        }
                        Ok(out_names)
                    }
                    _ => Err(ErrCode::Unsup),
                }
            }
        }
    }

    fn code_type(&self, code: &CoreCode, delta: &[(FType, Vec<String>)]) -> Result<FType, ErrCode> {
        match code {
            CoreCode::Var(k) => delta.get(*k).map(|(t, _)| t.clone()).ok_or(ErrCode::Type),
            CoreCode::Const(v) => Ok(v.ftype()),
            CoreCode::Let(e1, e2) => {
                let t1 = self.code_type(e1, delta)?;
                let mut d2 = delta.to_vec();
                d2.push((t1, Vec::new()));
                self.code_type(e2, &d2)
            }
            CoreCode::Zext(_, wo, _) | CoreCode::Sext(_, wo, _) => Ok(FType::Bv(*wo)),
            CoreCode::Extract(_, hi, lo, _) => Ok(FType::Bv(hi - lo + 1)),
            CoreCode::Concat(w1, w2, _, _) => Ok(FType::Bv(w1 + w2)),
            CoreCode::Bnot(c, _) => Ok(c.to_ftype()),
            CoreCode::Fst(e) => match self.code_type(e, delta)? {
                FType::Sig(ta, _) => Ok(*ta),
                _ => Err(ErrCode::Type),
            },
            CoreCode::Snd(e) => match self.code_type(e, delta)? {
                FType::Sig(_, tb) => Ok(*tb),
                _ => Err(ErrCode::Type),
            },
            CoreCode::Pair(a, b) => Ok(FType::Sig(
                Box::new(self.code_type(a, delta)?),
                Box::new(self.code_type(b, delta)?),
            )),
            CoreCode::BinOp(op, c, _, _) => {
                if op.is_bool_result() { Ok(FType::Bool) } else { Ok(c.to_ftype()) }
            }
            CoreCode::Eqb(_, _, _) => Ok(FType::Bool),
            CoreCode::Ite(t, _, _, _) => Ok(t.clone()),
            CoreCode::App(_, t2, _, _) => Ok(t2.clone()),
        }
    }

    fn encode_binop_lean(
        &mut self,
        op: BinOpKind,
        carrier: Carrier,
        sa: &str,
        sb: &str,
    ) -> Result<String, ErrCode> {
        self.bump_node()?;
        match (carrier, op) {
            (Carrier::Bool, BinOpKind::Band) => Ok(format!("({} && {})", sa, sb)),
            (Carrier::Bool, BinOpKind::Bor) => Ok(format!("({} || {})", sa, sb)),
            (Carrier::Bool, BinOpKind::Bxor) => Ok(format!("({} ^^ {})", sa, sb)),
            (Carrier::Nat, BinOpKind::Add) => { self.uses_arith = true; Ok(format!("({} + {})", sa, sb)) }
            (Carrier::Nat, BinOpKind::Sub) => { self.uses_arith = true; Ok(format!("({} - {})", sa, sb)) }
            (Carrier::Nat, BinOpKind::Mul) => { self.uses_arith = true; Ok(format!("({} * {})", sa, sb)) }
            (Carrier::Nat, BinOpKind::Div) => { self.uses_arith = true; Ok(format!("({} / {})", sa, sb)) }
            (Carrier::Nat, BinOpKind::Mod) => { self.uses_arith = true; Ok(format!("({} % {})", sa, sb)) }
            (Carrier::Nat, BinOpKind::Ltb) => { self.uses_arith = true; Ok(format!("(decide ({} < {}))", sa, sb)) }
            (Carrier::Nat, BinOpKind::Leb) => { self.uses_arith = true; Ok(format!("(decide ({} ≤ {}))", sa, sb)) }
            (Carrier::Int, BinOpKind::Add) => { self.uses_arith = true; Ok(format!("({} + {})", sa, sb)) }
            (Carrier::Int, BinOpKind::Sub) => { self.uses_arith = true; Ok(format!("({} - {})", sa, sb)) }
            (Carrier::Int, BinOpKind::Mul) => { self.uses_arith = true; Ok(format!("({} * {})", sa, sb)) }
            (Carrier::Int, BinOpKind::Div) => { self.uses_arith = true; Ok(format!("(Int.ediv {} {})", sa, sb)) }
            (Carrier::Int, BinOpKind::Mod) => { self.uses_arith = true; Ok(format!("(Int.emod {} {})", sa, sb)) }
            (Carrier::Int, BinOpKind::Ltb) => { self.uses_arith = true; Ok(format!("(decide ({} < {}))", sa, sb)) }
            (Carrier::Int, BinOpKind::Leb) => { self.uses_arith = true; Ok(format!("(decide ({} ≤ {}))", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::Add) => { self.uses_bv = true; Ok(format!("({} + {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::Sub) => { self.uses_bv = true; Ok(format!("({} - {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::Mul) => { self.uses_bv = true; Ok(format!("({} * {})", sa, sb)) }
            (Carrier::Bv(w), BinOpKind::Div) => {
                self.uses_bv = true;
                let va = self.fresh_name("ba");
                let vb = self.fresh_name("bb");
                Ok(format!(
                    "(let {} := {}; let {} := {}; if {} == BitVec.ofNat {} 0 then BitVec.ofNat {} 0 else {} / {})",
                    va, sa, vb, sb, vb, w, w, va, vb
                ))
            }
            (Carrier::Bv(w), BinOpKind::Mod) => {
                self.uses_bv = true;
                let va = self.fresh_name("ba");
                let vb = self.fresh_name("bb");
                Ok(format!(
                    "(let {} := {}; let {} := {}; if {} == BitVec.ofNat {} 0 then {} else {} % {})",
                    va, sa, vb, sb, vb, w, va, va, vb
                ))
            }
            (Carrier::Bv(_), BinOpKind::Band) => { self.uses_bv = true; Ok(format!("({} &&& {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::Bor) => { self.uses_bv = true; Ok(format!("({} ||| {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::Bxor) => { self.uses_bv = true; Ok(format!("({} ^^^ {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::Shl) => { self.uses_bv = true; Ok(format!("({} <<< {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::Lshr) => { self.uses_bv = true; Ok(format!("({} >>> {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::Ashr) => { self.uses_bv = true; Ok(format!("(BitVec.sshiftRight' {} {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::Ltb) => { self.uses_bv = true; Ok(format!("(BitVec.ult {} {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::Leb) => { self.uses_bv = true; Ok(format!("(BitVec.ule {} {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::SLtb) => { self.uses_bv = true; Ok(format!("(BitVec.slt {} {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::SLeb) => { self.uses_bv = true; Ok(format!("(BitVec.sle {} {})", sa, sb)) }
            _ => Err(ErrCode::Type),
        }
    }
}

fn wrap_lean_lets(bindings: &[(String, String)], body: String) -> String {
    let mut cur = body;
    for (name, expr) in bindings.iter().rev() {
        cur = format!("(let {} := {}; {})", name, expr, cur);
    }
    cur
}

/// Export a standalone proof-carrying Lean 4 theorem (`bv_decide` / `omega` / `grind`)
/// from the same `target_prop` seam as `encode_smt_query` (Phase 7.4).
pub fn encode_lean_bv_certificate(
    target_prop: &CoreTerm,
    lemmas: &BTreeMap<usize, Binding>,
    slots: &BTreeMap<usize, Binding>,
    ctx_types: &[CoreTerm],
    theorem_name: &str,
) -> Result<String, ErrCode> {
    let mut enc = LeanCertEncoder::new(lemmas, slots, ctx_types);
    for (j, ty) in ctx_types.iter().enumerate() {
        let tw = enc.ev.whnf(ty)?;
        if let Some(ft) = FType::from_core(&tw) {
            if ft.arity() <= MAX_FTYPE_ARITY {
                let names = enc.declare_ftype_binders(&format!("ctx_{}", j), &ft)?;
                enc.ctx_vars.insert(j, (ft, names));
                continue;
            }
        }
        if is_prop_syntax(&tw) {
            if let Ok(h) = enc.encode_prop(&tw) {
                enc.hyps.push(h);
            }
        }
    }

    let mut body = target_prop.clone();
    let mut pi_idx = 0usize;
    loop {
        let bw = enc.whnf_sharing(&body)?;
        match bw {
            CoreTerm::Eqv(a, b, f, g) => {
                let f_s = f.shift(1, 0);
                let g_s = g.shift(1, 0);
                let b_s = b.shift(1, 0);
                let lhs = CoreTerm::App(Box::new(f_s), Box::new(CoreTerm::Loc(0)));
                let rhs = CoreTerm::App(Box::new(g_s), Box::new(CoreTerm::Loc(0)));
                body = CoreTerm::Pi(a, Box::new(CoreTerm::Eq(Box::new(b_s), Box::new(lhs), Box::new(rhs))));
            }
            CoreTerm::Not(p) => {
                body = CoreTerm::Pi(p, Box::new(CoreTerm::Bot));
            }
            CoreTerm::Pi(dom, cod) => {
                let dom_w = enc.ev.whnf(&dom)?;
                if cod.has_free_loc(0) {
                    let ft = FType::from_core(&dom_w).ok_or(ErrCode::Unsup)?;
                    ft.check_arity()?;
                    let names = enc.declare_ftype_binders(&format!("pi_{}", pi_idx), &ft)?;
                    pi_idx += 1;
                    enc.local_vars.push((ft, names));
                    body = *cod;
                } else {
                    let cod_u = cod.unshift(1, 0);
                    if is_prop_syntax(&dom_w) {
                        let premise = enc.encode_prop(&dom_w)?;
                        enc.hyps.push(premise);
                        body = cod_u;
                    } else {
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

    let body_s = enc.encode_prop(&body)?;
    let mut header = String::new();
    let tactic = if enc.uses_bv && !enc.uses_arith {
        header.push_str("import Std.Tactic.BVDecide\n");
        "bv_decide"
    } else if !enc.uses_bv {
        "first | omega | grind"
    } else {
        header.push_str("import Std.Tactic.BVDecide\n");
        "first | bv_decide | grind"
    };
    header.push_str("set_option linter.unusedVariables false\n\n");

    let mut sig_parts: Vec<String> = Vec::new();
    for (name, ty) in &enc.binders {
        sig_parts.push(format!("({} : {})", name, ty));
    }
    for (i, h) in enc.hyps.iter().enumerate() {
        sig_parts.push(format!("(h_{} : {})", i, h));
    }
    let sig_str = if sig_parts.is_empty() {
        String::new()
    } else {
        format!(" {}", sig_parts.join(" "))
    };
    Ok(format!(
        "{}theorem {}{} :\n    {} := by\n  {}\n\n#print axioms {}\n",
        header, theorem_name, sig_str, body_s, tactic, theorem_name
    ))
}

/// Export both SMT-LIB2 script and Lean 4 proof-carrying certificate off the `encode_smt_query` seam.
pub fn export_smt_and_lean_certificate(
    target_prop: &CoreTerm,
    lemmas: &BTreeMap<usize, Binding>,
    slots: &BTreeMap<usize, Binding>,
    ctx_types: &[CoreTerm],
    timeout_ms: u32,
    theorem_name: &str,
) -> Result<TrackACertificate, ErrCode> {
    let encoded = encode_smt_query(target_prop, lemmas, slots, ctx_types, timeout_ms)?;
    let lean_module = encode_lean_bv_certificate(target_prop, lemmas, slots, ctx_types, theorem_name).ok();
    Ok(TrackACertificate {
        smt_script: encoded.script,
        lean_module,
    })
}
