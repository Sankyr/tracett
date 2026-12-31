//! `O_SMT` SMT-LIB2 encoder + Z3 backend (in-process `libz3.so` FFI via `libloading`
//! with automatic `z3` CLI fallback). Implements Spec Section 4.8 & Section 5.5.

use crate::ast::*;
use crate::core_term::*;
use crate::eval::*;
use num_bigint::{BigInt, BigUint, Sign};
use num_traits::Signed;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::{c_char, c_void, CStr, CString};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub enum SmtOutcome {
    Unsat,
    /// Formal refutation (`FAIL E_CONF [WIT ...]`): zero unencoded context & zero UF abstractions.
    Refuted {
        wit: Vec<WitItem>,
        peeled_pi_types: Vec<FType>,
    },
    /// Untrusted counterexample (`FAIL E_TEST [WIT ...]`): non-empty WIT under unencoded ctx or UF abstraction.
    Counterexample {
        wit: Vec<WitItem>,
        peeled_pi_types: Vec<FType>,
    },
}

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
// Z3 Backend (libz3.so FFI with CLI fallback)
// ============================================================================

type Z3Config = *mut c_void;
type Z3Context = *mut c_void;

struct LibZ3 {
    _lib: libloading::Library,
    mk_config: unsafe extern "C" fn() -> Z3Config,
    set_param_value: unsafe extern "C" fn(Z3Config, *const c_char, *const c_char),
    del_config: unsafe extern "C" fn(Z3Config),
    mk_context: unsafe extern "C" fn(Z3Config) -> Z3Context,
    del_context: unsafe extern "C" fn(Z3Context),
    set_error_handler: unsafe extern "C" fn(Z3Context, Option<unsafe extern "C" fn(Z3Context, u32)>),
    eval_smtlib2_string: unsafe extern "C" fn(Z3Context, *const c_char) -> *const c_char,
}

unsafe extern "C" fn noop_z3_error_handler(_ctx: Z3Context, _code: u32) {}

unsafe impl Send for LibZ3 {}
unsafe impl Sync for LibZ3 {}

impl LibZ3 {
    fn try_load() -> Option<Self> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(p) = std::env::var("TRACETT_LIBZ3") {
            candidates.push(PathBuf::from(p));
        }
        // Workspace .venv python site-packages z3 lib
        if let Ok(cwd) = std::env::current_dir() {
            for py in ["python3.14", "python3.13", "python3.12", "python3.11"] {
                candidates.push(cwd.join(format!(".venv/lib/{}/site-packages/z3/lib/libz3.so", py)));
            }
            // Also check parent dirs (e.g. when cargo test runs inside crates/tracett-core)
            if let Some(p1) = cwd.parent() {
                for py in ["python3.14", "python3.13", "python3.12", "python3.11"] {
                    candidates.push(p1.join(format!(".venv/lib/{}/site-packages/z3/lib/libz3.so", py)));
                }
                if let Some(p2) = p1.parent() {
                    for py in ["python3.14", "python3.13", "python3.12", "python3.11"] {
                        candidates.push(p2.join(format!(".venv/lib/{}/site-packages/z3/lib/libz3.so", py)));
                    }
                }
            }
        }
        candidates.push(PathBuf::from("libz3.so"));
        candidates.push(PathBuf::from("/usr/lib/x86_64-linux-gnu/libz3.so"));

        for path in candidates {
            let lib = unsafe { libloading::Library::new(&path) };
            if let Ok(lib) = lib {
                unsafe {
                    let mk_config = *lib.get::<unsafe extern "C" fn() -> Z3Config>(b"Z3_mk_config\0").ok()?;
                    let set_param_value = *lib
                        .get::<unsafe extern "C" fn(Z3Config, *const c_char, *const c_char)>(b"Z3_set_param_value\0")
                        .ok()?;
                    let del_config = *lib.get::<unsafe extern "C" fn(Z3Config)>(b"Z3_del_config\0").ok()?;
                    let mk_context = *lib.get::<unsafe extern "C" fn(Z3Config) -> Z3Context>(b"Z3_mk_context\0").ok()?;
                    let del_context = *lib.get::<unsafe extern "C" fn(Z3Context)>(b"Z3_del_context\0").ok()?;
                    let set_error_handler = *lib
                        .get::<unsafe extern "C" fn(Z3Context, Option<unsafe extern "C" fn(Z3Context, u32)>)>(
                            b"Z3_set_error_handler\0",
                        )
                        .ok()?;
                    let eval_smtlib2_string = *lib
                        .get::<unsafe extern "C" fn(Z3Context, *const c_char) -> *const c_char>(
                            b"Z3_eval_smtlib2_string\0",
                        )
                        .ok()?;
                    return Some(LibZ3 {
                        _lib: lib,
                        mk_config,
                        set_param_value,
                        del_config,
                        mk_context,
                        del_context,
                        set_error_handler,
                        eval_smtlib2_string,
                    });
                }
            }
        }
        None
    }

    fn eval_check_and_model(&self, script: &str, query_vars: &[String], timeout_ms: u32) -> Result<(String, String), ErrCode> {
        let c_script = CString::new(script).map_err(|_| ErrCode::Unsup)?;
        let c_key = CString::new("timeout").unwrap();
        let c_val = CString::new(timeout_ms.to_string()).unwrap();
        let c_rlimit_key = CString::new("rlimit").unwrap();
        // Deterministic Z3 resource cap (~2M ticks ≈ <1s, prevents MBQI/NLSAT hangs while comfortably solving BV32/BV64)
        let c_rlimit_val = CString::new("2000000").unwrap();
        unsafe {
            let cfg = (self.mk_config)();
            (self.set_param_value)(cfg, c_key.as_ptr(), c_val.as_ptr());
            (self.set_param_value)(cfg, c_rlimit_key.as_ptr(), c_rlimit_val.as_ptr());
            let ctx = (self.mk_context)(cfg);
            (self.set_error_handler)(ctx, Some(noop_z3_error_handler));
            let res_ptr = (self.eval_smtlib2_string)(ctx, c_script.as_ptr());
            let status_raw = if res_ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(res_ptr).to_string_lossy().into_owned()
            };
            let status = status_raw.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("").to_string();
            let model_raw = if status == "sat" && !query_vars.is_empty() {
                let gv = format!("(get-value ({}))\n", query_vars.join(" "));
                if let Ok(c_gv) = CString::new(gv) {
                    let m_ptr = (self.eval_smtlib2_string)(ctx, c_gv.as_ptr());
                    if m_ptr.is_null() {
                        String::new()
                    } else {
                        CStr::from_ptr(m_ptr).to_string_lossy().into_owned()
                    }
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            (self.del_context)(ctx);
            (self.del_config)(cfg);
            Ok((status, model_raw))
        }
    }
}

fn get_libz3() -> Option<&'static LibZ3> {
    static Z3: OnceLock<Option<LibZ3>> = OnceLock::new();
    Z3.get_or_init(LibZ3::try_load).as_ref()
}

pub fn run_z3_check_and_model(script: &str, query_vars: &[String], timeout_ms: u32) -> Result<(String, String), ErrCode> {
    if let Some(lib) = get_libz3() {
        return lib.eval_check_and_model(script, query_vars, timeout_ms);
    }
    // Fallback to CLI `z3`
    let mut z3_bin = PathBuf::from("z3");
    if let Ok(cwd) = std::env::current_dir() {
        for candidate in [
            cwd.join(".venv/bin/z3"),
            cwd.join("../.venv/bin/z3"),
            cwd.join("../../.venv/bin/z3"),
        ] {
            if candidate.exists() {
                z3_bin = candidate;
                break;
            }
        }
    }
    let secs = (timeout_ms / 1000).max(1);
    let mut full = script.to_string();
    if !query_vars.is_empty() {
        full.push_str(&format!("(get-value ({}))\n", query_vars.join(" ")));
    }
    let mut child = Command::new(z3_bin)
        .arg("-smt2")
        .arg("-in")
        .arg(format!("-T:{}", secs))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| ErrCode::Fuel)?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(full.as_bytes());
    }
    let output = child.wait_with_output().map_err(|_| ErrCode::Fuel)?;
    let raw = String::from_utf8_lossy(&output.stdout).into_owned();
    let mut lines = raw.lines().map(str::trim).filter(|l| !l.is_empty());
    let status = lines.next().unwrap_or("").to_string();
    let model = lines.collect::<Vec<_>>().join(" ");
    Ok((status, model))
}

// ============================================================================
// SMT-LIB2 Encoder (Spec Section 4.8)
// ============================================================================

struct SmtEncoder<'a> {
    ev: EvalCtx<'a>,
    decls: Vec<String>,
    asserts: Vec<String>,
    node_count: usize,
    next_tmp: usize,
    used_uf: bool,
    uf_cache: HashMap<(CoreTerm, FType), Vec<String>>,
    /// Map ctx level `$j` -> flattened SMT var names + FType
    ctx_vars: BTreeMap<usize, (FType, Vec<String>)>,
    /// Local bound variables stack (`^0` is `local_vars.last()`): `(FType, Vec<String>)`
    local_vars: Vec<(FType, Vec<String>)>,
}

impl<'a> SmtEncoder<'a> {
    fn new(
        lemmas: &'a BTreeMap<usize, Binding>,
        slots: &'a BTreeMap<usize, Binding>,
        ctx_types: &'a [CoreTerm],
    ) -> Self {
        Self {
            ev: EvalCtx::new(lemmas, slots, ctx_types, MAX_NBE_STEPS),
            decls: Vec::new(),
            asserts: Vec::new(),
            node_count: 0,
            next_tmp: 0,
            used_uf: false,
            uf_cache: HashMap::new(),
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

    fn declare_ftype_consts(&mut self, prefix: &str, ft: &FType) -> Result<Vec<String>, ErrCode> {
        ft.check_arity()?;
        let flat = ft.flatten();
        let mut names = Vec::with_capacity(flat.len());
        for (i, leaf) in flat.into_iter().enumerate() {
            let name = format!("{}_{}", prefix, i);
            self.decls.push(format!("(declare-const {} {})", name, smt_sort(&leaf)));
            if leaf == FType::Nat {
                self.asserts.push(format!("(assert (>= {} 0))", name));
            }
            names.push(name);
        }
        Ok(names)
    }

    fn encode_prop(&mut self, p: &CoreTerm) -> Result<String, ErrCode> {
        self.bump_node()?;
        // Sharing-preserving partial eval at head: unfold slots/lemmas/Eqv/Not/Iff, keep CoreTerm::Let!
        let pw = self.whnf_sharing(p)?;
        match pw {
            CoreTerm::Top => Ok("true".to_string()),
            CoreTerm::Bot => Ok("false".to_string()),
            CoreTerm::And(a, b) => {
                let sa = self.encode_prop(&a)?;
                let sb = self.encode_prop(&b)?;
                Ok(format!("(and {} {})", sa, sb))
            }
            CoreTerm::Or(a, b) => {
                let sa = self.encode_prop(&a)?;
                let sb = self.encode_prop(&b)?;
                Ok(format!("(or {} {})", sa, sb))
            }
            CoreTerm::Not(a) => {
                let sa = self.encode_prop(&a)?;
                Ok(format!("(not {})", sa))
            }
            CoreTerm::Iff(a, b) => {
                let sa = self.encode_prop(&a)?;
                let sb = self.encode_prop(&b)?;
                Ok(format!("(= {} {})", sa, sb))
            }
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
                        let lhs = self.encode_prop(&dom_w)?;
                        let rhs = self.encode_prop(&cod_u)?;
                        return Ok(format!("(=> {} {})", lhs, rhs));
                    }
                    // Non-dependent FType -> Prop: quantifier over inhabited FType, equivalent to cod_u!
                    let ft = FType::from_core(&dom_w).ok_or(ErrCode::Unsup)?;
                    ft.check_arity()?;
                    return self.encode_prop(&cod_u);
                }
                // Dependent quantifier (pi A P): A must be FType (never Prop!)
                let ft = FType::from_core(&dom_w).ok_or(ErrCode::Unsup)?;
                ft.check_arity()?;
                let flat = ft.flatten();
                let mut binders = Vec::with_capacity(flat.len());
                let mut names = Vec::with_capacity(flat.len());
                let mut nat_guards = Vec::new();
                for leaf in &flat {
                    let v = self.fresh_name("q");
                    binders.push(format!("({} {})", v, smt_sort(leaf)));
                    if *leaf == FType::Nat {
                        nat_guards.push(format!("(>= {} 0)", v));
                    }
                    names.push(v);
                }
                self.local_vars.push((ft, names));
                let body_s = self.encode_prop(&cod);
                self.local_vars.pop();
                let body_s = body_s?;
                let guarded = if nat_guards.is_empty() {
                    body_s
                } else {
                    let g = if nat_guards.len() == 1 {
                        nat_guards[0].clone()
                    } else {
                        format!("(and {})", nat_guards.join(" "))
                    };
                    format!("(=> {} {})", g, body_s)
                };
                Ok(format!("(forall ({}) {})", binders.join(" "), guarded))
            }
            CoreTerm::Ex(dom, cod) => {
                let dom_w = self.ev.whnf(&dom)?;
                let ft = FType::from_core(&dom_w).ok_or(ErrCode::Unsup)?;
                ft.check_arity()?;
                let flat = ft.flatten();
                let mut binders = Vec::with_capacity(flat.len());
                let mut names = Vec::with_capacity(flat.len());
                let mut nat_guards = Vec::new();
                for leaf in &flat {
                    let v = self.fresh_name("e");
                    binders.push(format!("({} {})", v, smt_sort(leaf)));
                    if *leaf == FType::Nat {
                        nat_guards.push(format!("(>= {} 0)", v));
                    }
                    names.push(v);
                }
                self.local_vars.push((ft, names));
                let body_s = self.encode_prop(&cod);
                self.local_vars.pop();
                let body_s = body_s?;
                let guarded = if nat_guards.is_empty() {
                    body_s
                } else {
                    format!("(and {} {})", nat_guards.join(" "), body_s)
                };
                Ok(format!("(exists ({}) {})", binders.join(" "), guarded))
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
                        bindings.push(format!("({} {})", v, expr));
                        names.push(v);
                    }
                    self.local_vars.push((ft, names));
                    let body_s = self.encode_prop(&body);
                    self.local_vars.pop();
                    Ok(format!("(let ({}) {})", bindings.join(" "), body_s?))
                } else {
                    // ζ-unfold non-FType let (e.g. Code or function)
                    self.encode_prop(&body.subst_loc_and_pop(&def))
                }
            }
            CoreTerm::Ite(c, th, el) => {
                let sc = self.encode_scalar(&c, &FType::Bool)?;
                let st = self.encode_prop(&th)?;
                let se = self.encode_prop(&el)?;
                Ok(format!("(ite {} {} {})", sc, st, se))
            }
            CoreTerm::Eq(ty, lhs, rhs) => {
                let tw = self.ev.whnf(&ty)?;
                // Eq permitted ONLY at FType! (Never Prop, Type, pi, Code)
                let ft = FType::from_core(&tw).ok_or(ErrCode::Unsup)?;
                ft.check_arity()?;
                let lv = self.encode_val(&lhs, &ft)?;
                let rv = self.encode_val(&rhs, &ft)?;
                if lv.len() == 1 {
                    Ok(format!("(= {} {})", lv[0], rv[0]))
                } else {
                    let eqs: Vec<String> = lv.iter().zip(rv.iter()).map(|(a, b)| format!("(= {} {})", a, b)).collect();
                    Ok(format!("(and {})", eqs.join(" ")))
                }
            }
            CoreTerm::CmpProp(op, carrier, x, y) => {
                let ft = carrier.to_ftype();
                let sx = self.encode_scalar(&x, &ft)?;
                let sy = self.encode_scalar(&y, &ft)?;
                let smt_op = match (op, carrier) {
                    (CmpPropOp::Lt, Carrier::Nat | Carrier::Int) => "<",
                    (CmpPropOp::Le, Carrier::Nat | Carrier::Int) => "<=",
                    (CmpPropOp::Lt, Carrier::Bv(_)) => "bvult",
                    (CmpPropOp::Le, Carrier::Bv(_)) => "bvule",
                    (CmpPropOp::SLt, Carrier::Bv(_)) => "bvslt",
                    (CmpPropOp::SLe, Carrier::Bv(_)) => "bvsle",
                    _ => return Err(ErrCode::Type),
                };
                Ok(format!("({} {} {})", smt_op, sx, sy))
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

    /// Encode an `FType` term into its flattened scalar SMT-LIB2 expressions.
    fn encode_val(&mut self, t: &CoreTerm, expected: &FType) -> Result<Vec<String>, ErrCode> {
        self.bump_node()?;
        let tw = self.whnf_sharing(t)?;
        match tw {
            CoreTerm::BoolLit(true) => Ok(vec!["true".to_string()]),
            CoreTerm::BoolLit(false) => Ok(vec!["false".to_string()]),
            CoreTerm::NatLit(n) => Ok(vec![n.to_string()]),
            CoreTerm::IntLit(n) => Ok(vec![smt_int_lit(&n)]),
            CoreTerm::BvLit(w, v) => Ok(vec![format!("(_ bv{} {})", v, w)]),
            CoreTerm::Ctx(j) => {
                if let Some((_, names)) = self.ctx_vars.get(&j) {
                    Ok(names.clone())
                } else {
                    self.abstract_uf(&CoreTerm::Ctx(j), expected)
                }
            }
            CoreTerm::Loc(k) => {
                let idx = self.local_vars.len().checked_sub(1 + k).ok_or(ErrCode::Type)?;
                Ok(self.local_vars[idx].1.clone())
            }
            CoreTerm::Succ(a) => {
                let sa = self.encode_scalar(&a, &FType::Nat)?;
                Ok(vec![format!("(+ {} 1)", sa)])
            }
            CoreTerm::Ipos(a) => {
                let sa = self.encode_scalar(&a, &FType::Nat)?;
                Ok(vec![sa])
            }
            CoreTerm::Ineg(a) => {
                let sa = self.encode_scalar(&a, &FType::Nat)?;
                Ok(vec![format!("(- (- 1) {})", sa)])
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
                if vt.len() == 1 {
                    Ok(vec![format!("(ite {} {} {})", sc, vt[0], ve[0])])
                } else {
                    let cv = self.fresh_name("ic");
                    Ok(vt
                        .iter()
                        .zip(ve.iter())
                        .map(|(a, b)| format!("(let (({} {})) (ite {} {} {}))", cv, sc, cv, a, b))
                        .collect())
                }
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
                        bindings.push(format!("({} {})", v, expr));
                        names.push(v);
                    }
                    self.local_vars.push((ft, names));
                    let res = self.encode_val(&body, expected);
                    self.local_vars.pop();
                    let res = res?;
                    let bind_str = bindings.join(" ");
                    Ok(res
                        .into_iter()
                        .map(|r| format!("(let ({}) {})", bind_str, r))
                        .collect())
                } else {
                    self.encode_val(&body.subst_loc_and_pop(&def), expected)
                }
            }
            CoreTerm::Bnot(carrier, x) => {
                let sx = self.encode_scalar(&x, &carrier.to_ftype())?;
                match carrier {
                    Carrier::Bool => Ok(vec![format!("(not {})", sx)]),
                    Carrier::Bv(_) => Ok(vec![format!("(bvnot {})", sx)]),
                    _ => Err(ErrCode::Type),
                }
            }
            CoreTerm::Zext(wi, wo, x) => {
                let sx = self.encode_scalar(&x, &FType::Bv(wi))?;
                if wo == wi {
                    Ok(vec![sx])
                } else {
                    Ok(vec![format!("((_ zero_extend {}) {})", wo - wi, sx)])
                }
            }
            CoreTerm::Sext(wi, wo, x) => {
                let sx = self.encode_scalar(&x, &FType::Bv(wi))?;
                if wo == wi {
                    Ok(vec![sx])
                } else {
                    Ok(vec![format!("((_ sign_extend {}) {})", wo - wi, sx)])
                }
            }
            CoreTerm::Extract(wi, hi, lo, x) => {
                let sx = self.encode_scalar(&x, &FType::Bv(wi))?;
                Ok(vec![format!("((_ extract {} {}) {})", hi, lo, sx)])
            }
            CoreTerm::BvConcat(w1, w2, a, b) => {
                let sa = self.encode_scalar(&a, &FType::Bv(w1))?;
                let sb = self.encode_scalar(&b, &FType::Bv(w2))?;
                Ok(vec![format!("(concat {} {})", sa, sb)])
            }
            CoreTerm::BinOp(op, carrier, a, b) => {
                let ft = carrier.to_ftype();
                let sa = self.encode_scalar(&a, &ft)?;
                let sb = self.encode_scalar(&b, &ft)?;
                Ok(vec![self.encode_binop_smt(op, carrier, &sa, &sb)?])
            }
            CoreTerm::Eqb(ty, a, b) => {
                let tw = self.ev.whnf(&ty)?;
                let ft = FType::from_core(&tw).ok_or(ErrCode::Unsup)?;
                ft.check_arity()?;
                let la = self.encode_val(&a, &ft)?;
                let lb = self.encode_val(&b, &ft)?;
                if la.len() == 1 {
                    Ok(vec![format!("(= {} {})", la[0], lb[0])])
                } else {
                    let eqs: Vec<String> = la.iter().zip(lb.iter()).map(|(x, y)| format!("(= {} {})", x, y)).collect();
                    Ok(vec![format!("(and {})", eqs.join(" "))])
                }
            }
            CoreTerm::Run(ta, _tb, c, Some(x)) => {
                let cw = self.whnf_sharing(&c)?;
                match cw {
                    CoreTerm::CodeExpr(ref code) => {
                        let x_leaves = self.encode_val(&x, &ta)?;
                        self.encode_code_dag(code, &ta, &x_leaves, expected)
                    }
                    CoreTerm::Ite(cond, c1, c2) => {
                        let dist = CoreTerm::Ite(
                            cond,
                            Box::new(CoreTerm::Run(ta.clone(), _tb.clone(), c1, Some(x.clone()))),
                            Box::new(CoreTerm::Run(ta, _tb, c2, Some(x))),
                        );
                        self.encode_val(&dist, expected)
                    }
                    _ => self.abstract_uf(&CoreTerm::Run(ta, _tb, Box::new(cw), Some(x)), expected),
                }
            }
            CoreTerm::Cost(ta, tb, c) => {
                let cw = self.ev.whnf(&CoreTerm::Cost(ta.clone(), tb.clone(), c.clone()))?;
                if matches!(cw, CoreTerm::Cost(_, _, _)) {
                    self.abstract_uf(&cw, &FType::Nat)
                } else {
                    self.encode_val(&cw, &FType::Nat)
                }
            }
            other => self.abstract_uf(&other, expected),
        }
    }

    /// Encode a `CoreCode` DAG in a single pass with scoped SMT `(let ...)` bindings
    /// (zero exponential blowup on `c_let` / `c_app` even for multi-output `sig`!).
    fn encode_code_dag(
        &mut self,
        code: &CoreCode,
        in_ty: &FType,
        in_leaves: &[String],
        _out_ty: &FType,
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
        // Wrap each output expression in the topological chain of scoped `(let ...)` bindings.
        // For scalar outputs (len == 1, the overwhelmingly common case), zero duplication!
        // For multi-leaf sig outputs, bind each intermediate once per leaf via shared let chain.
        let wrapped = out_exprs
            .into_iter()
            .map(|leaf| wrap_nested_lets(&let_bindings, leaf))
            .collect();
        Ok(wrapped)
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
                ScalarVal::Nat(n) => n.to_string(),
                ScalarVal::Int(n) => smt_int_lit(n),
                ScalarVal::Bv(w, x) => format!("(_ bv{} {})", x, w),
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
                let v = self.encode_code_node(e, delta, bindings)?;
                if wo == wi {
                    Ok(v)
                } else {
                    Ok(vec![format!("((_ zero_extend {}) {})", wo - wi, v[0])])
                }
            }
            CoreCode::Sext(wi, wo, e) => {
                let v = self.encode_code_node(e, delta, bindings)?;
                if wo == wi {
                    Ok(v)
                } else {
                    Ok(vec![format!("((_ sign_extend {}) {})", wo - wi, v[0])])
                }
            }
            CoreCode::Extract(_, hi, lo, e) => {
                let v = self.encode_code_node(e, delta, bindings)?;
                Ok(vec![format!("((_ extract {} {}) {})", hi, lo, v[0])])
            }
            CoreCode::Concat(_, _, a, b) => {
                let va = self.encode_code_node(a, delta, bindings)?;
                let vb = self.encode_code_node(b, delta, bindings)?;
                Ok(vec![format!("(concat {} {})", va[0], vb[0])])
            }
            CoreCode::Bnot(c, e) => {
                let v = self.encode_code_node(e, delta, bindings)?;
                match c {
                    Carrier::Bool => Ok(vec![format!("(not {})", v[0])]),
                    Carrier::Bv(_) => Ok(vec![format!("(bvnot {})", v[0])]),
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
                Ok(vec![self.encode_binop_smt(*op, *carrier, &va[0], &vb[0])?])
            }
            CoreCode::Eqb(_, a, b) => {
                let va = self.encode_code_node(a, delta, bindings)?;
                let vb = self.encode_code_node(b, delta, bindings)?;
                if va.len() == 1 {
                    Ok(vec![format!("(= {} {})", va[0], vb[0])])
                } else {
                    let eqs: Vec<String> = va.iter().zip(vb.iter()).map(|(x, y)| format!("(= {} {})", x, y)).collect();
                    Ok(vec![format!("(and {})", eqs.join(" "))])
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
                    .map(|(x, y)| format!("(ite {} {} {})", c_name, x, y))
                    .collect())
            }
            CoreCode::App(t1, t2, f, e) => {
                let ve = self.encode_code_node(e, delta, bindings)?;
                let fw = self.whnf_sharing(f)?;
                match fw {
                    CoreTerm::CodeExpr(ref sub_code) => {
                        // Bind input once in the SAME topological bindings vector!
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
                    _ => {
                        let _ = t2;
                        Err(ErrCode::Unsup)
                    }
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

    fn encode_binop_smt(
        &mut self,
        op: BinOpKind,
        carrier: Carrier,
        sa: &str,
        sb: &str,
    ) -> Result<String, ErrCode> {
        self.bump_node()?;
        match (carrier, op) {
            (Carrier::Bool, BinOpKind::Band) => Ok(format!("(and {} {})", sa, sb)),
            (Carrier::Bool, BinOpKind::Bor) => Ok(format!("(or {} {})", sa, sb)),
            (Carrier::Bool, BinOpKind::Bxor) => Ok(format!("(xor {} {})", sa, sb)),
            (Carrier::Nat, BinOpKind::Add) => Ok(format!("(+ {} {})", sa, sb)),
            (Carrier::Nat, BinOpKind::Sub) => {
                let va = self.fresh_name("na");
                let vb = self.fresh_name("nb");
                Ok(format!("(let (({} {}) ({} {})) (ite (< {} {}) 0 (- {} {})))", va, sa, vb, sb, va, vb, va, vb))
            }
            (Carrier::Nat, BinOpKind::Mul) => Ok(format!("(* {} {})", sa, sb)),
            (Carrier::Nat, BinOpKind::Div) => {
                let va = self.fresh_name("na");
                let vb = self.fresh_name("nb");
                Ok(format!("(let (({} {}) ({} {})) (ite (= {} 0) 0 (div {} {})))", va, sa, vb, sb, vb, va, vb))
            }
            (Carrier::Nat, BinOpKind::Mod) => {
                let va = self.fresh_name("na");
                let vb = self.fresh_name("nb");
                Ok(format!("(let (({} {}) ({} {})) (ite (= {} 0) {} (mod {} {})))", va, sa, vb, sb, vb, va, va, vb))
            }
            (Carrier::Nat, BinOpKind::Ltb) => Ok(format!("(< {} {})", sa, sb)),
            (Carrier::Nat, BinOpKind::Leb) => Ok(format!("(<= {} {})", sa, sb)),
            (Carrier::Int, BinOpKind::Add) => Ok(format!("(+ {} {})", sa, sb)),
            (Carrier::Int, BinOpKind::Sub) => Ok(format!("(- {} {})", sa, sb)),
            (Carrier::Int, BinOpKind::Mul) => Ok(format!("(* {} {})", sa, sb)),
            (Carrier::Int, BinOpKind::Div) => {
                let va = self.fresh_name("ia");
                let vb = self.fresh_name("ib");
                Ok(format!("(let (({} {}) ({} {})) (ite (= {} 0) 0 (div {} {})))", va, sa, vb, sb, vb, va, vb))
            }
            (Carrier::Int, BinOpKind::Mod) => {
                let va = self.fresh_name("ia");
                let vb = self.fresh_name("ib");
                Ok(format!("(let (({} {}) ({} {})) (ite (= {} 0) {} (mod {} {})))", va, sa, vb, sb, vb, va, va, vb))
            }
            (Carrier::Int, BinOpKind::Ltb) => Ok(format!("(< {} {})", sa, sb)),
            (Carrier::Int, BinOpKind::Leb) => Ok(format!("(<= {} {})", sa, sb)),
            (Carrier::Bv(w), BinOpKind::Add) => { let _ = w; Ok(format!("(bvadd {} {})", sa, sb)) }
            (Carrier::Bv(_), BinOpKind::Sub) => Ok(format!("(bvsub {} {})", sa, sb)),
            (Carrier::Bv(_), BinOpKind::Mul) => Ok(format!("(bvmul {} {})", sa, sb)),
            (Carrier::Bv(w), BinOpKind::Div) => {
                // CRITICAL: SMT bvudiv x 0 is ~0, NOT 0! Explicit zero-guard mandatory!
                let va = self.fresh_name("ba");
                let vb = self.fresh_name("bb");
                Ok(format!(
                    "(let (({} {}) ({} {})) (ite (= {} (_ bv0 {})) (_ bv0 {}) (bvudiv {} {})))",
                    va, sa, vb, sb, vb, w, w, va, vb
                ))
            }
            (Carrier::Bv(w), BinOpKind::Mod) => {
                let va = self.fresh_name("ba");
                let vb = self.fresh_name("bb");
                Ok(format!(
                    "(let (({} {}) ({} {})) (ite (= {} (_ bv0 {})) {} (bvurem {} {})))",
                    va, sa, vb, sb, vb, w, va, va, vb
                ))
            }
            (Carrier::Bv(_), BinOpKind::Band) => Ok(format!("(bvand {} {})", sa, sb)),
            (Carrier::Bv(_), BinOpKind::Bor) => Ok(format!("(bvor {} {})", sa, sb)),
            (Carrier::Bv(_), BinOpKind::Bxor) => Ok(format!("(bvxor {} {})", sa, sb)),
            (Carrier::Bv(_), BinOpKind::Shl) => Ok(format!("(bvshl {} {})", sa, sb)),
            (Carrier::Bv(_), BinOpKind::Lshr) => Ok(format!("(bvlshr {} {})", sa, sb)),
            (Carrier::Bv(_), BinOpKind::Ashr) => Ok(format!("(bvashr {} {})", sa, sb)),
            (Carrier::Bv(_), BinOpKind::Ltb) => Ok(format!("(bvult {} {})", sa, sb)),
            (Carrier::Bv(_), BinOpKind::Leb) => Ok(format!("(bvule {} {})", sa, sb)),
            (Carrier::Bv(_), BinOpKind::SLtb) => Ok(format!("(bvslt {} {})", sa, sb)),
            (Carrier::Bv(_), BinOpKind::SLeb) => Ok(format!("(bvsle {} {})", sa, sb)),
            _ => Err(ErrCode::Type),
        }
    }

    fn abstract_uf(&mut self, term: &CoreTerm, expected: &FType) -> Result<Vec<String>, ErrCode> {
        // Quantifier-free only: cannot abstract term capturing bound Loc(k)!
        if term.has_any_free_loc(0) {
            return Err(ErrCode::Unsup);
        }
        expected.check_arity()?;
        let key = (term.clone(), expected.clone());
        if let Some(cached) = self.uf_cache.get(&key) {
            return Ok(cached.clone());
        }
        let prefix = self.fresh_name("uf");
        let names = self.declare_ftype_consts(&prefix, expected)?;
        self.used_uf = true;
        self.uf_cache.insert(key, names.clone());
        Ok(names)
    }

    /// Sharing-preserving WHNF: unfolds transparent `@k`/`Lk` and β-reduces `App`,
    /// but does NOT ζ-unfold `CoreTerm::Let` (so `encode_prop`/`encode_val` can emit SMT `let`).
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
}

/// Encoded SMT-LIB2 obligation produced from a Track-A/Track-B `Prop` goal.
///
/// Separating formula encoding (`encode_smt_query`) from solver invocation
/// (`run_z3_check_and_model`) provides a clean seam for Phase 7.4 proof-carrying
/// export (`bv_decide` / Alethe / LRAT certification).
#[derive(Debug, Clone)]
pub struct EncodedSmtQuery {
    pub script: String,
    pub query_vars: Vec<String>,
    pub queried_ctxs: Vec<(usize, FType, Vec<String>)>,
    pub peeled_pi_types: Vec<FType>,
    pub peeled_pi_names: Vec<Vec<String>>,
    pub has_unencoded_ctx: bool,
    pub used_uf: bool,
}

/// Encode `target_prop : Prop` into a self-contained SMT-LIB2 script and model query metadata.
pub fn encode_smt_query(
    target_prop: &CoreTerm,
    lemmas: &BTreeMap<usize, Binding>,
    slots: &BTreeMap<usize, Binding>,
    ctx_types: &[CoreTerm],
    timeout_ms: u32,
) -> Result<EncodedSmtQuery, ErrCode> {
    let mut enc = SmtEncoder::new(lemmas, slots, ctx_types);

    // 1. Classify context variables `$0..$(d-1)`
    let mut has_unencoded_ctx = false;
    let mut encoded_prop_hyps: Vec<(usize, CoreTerm)> = Vec::new();
    let mut benign_candidates: Vec<(usize, CoreTerm)> = Vec::new();

    // First pass: declare FType ctx vars so Prop hypotheses can reference them
    for (j, ty) in ctx_types.iter().enumerate() {
        let tw = enc.ev.whnf(ty)?;
        if let Some(ft) = FType::from_core(&tw) {
            if ft.arity() <= MAX_FTYPE_ARITY {
                let names = enc.declare_ftype_consts(&format!("ctx_{}", j), &ft)?;
                enc.ctx_vars.insert(j, (ft, names));
                continue;
            }
        }
        benign_candidates.push((j, tw));
    }

    // Second pass: encode Prop hypotheses, track remaining context vars
    let mut unencoded_candidates: Vec<(usize, CoreTerm)> = Vec::new();
    for (j, tw) in benign_candidates {
        if is_prop_syntax(&tw) {
            // Try encoding hypothesis
            let saved_decls = enc.decls.len();
            let saved_asserts = enc.asserts.len();
            let saved_uf = enc.used_uf;
            if let Ok(s) = enc.encode_prop(&tw) {
                enc.asserts.push(format!("(assert {})", s));
                encoded_prop_hyps.push((j, tw));
            } else {
                enc.decls.truncate(saved_decls);
                enc.asserts.truncate(saved_asserts);
                enc.used_uf = saved_uf;
                unencoded_candidates.push((j, tw));
            }
        } else {
            unencoded_candidates.push((j, tw));
        }
    }

    // Check if any remaining context var is referenced OR not provably inhabited benign
    let mut referenced_ctxs = BTreeSet::new();
    {
        let (mut sl, mut h) = (BTreeSet::new(), BTreeSet::new());
        target_prop.collect_refs(&mut sl, &mut referenced_ctxs, &mut h);
        for (_, hty) in &encoded_prop_hyps {
            hty.collect_refs(&mut sl, &mut referenced_ctxs, &mut h);
        }
    }
    for (j, tw) in unencoded_candidates {
        if referenced_ctxs.contains(&j) || !is_benign_inhabited(&tw) {
            has_unencoded_ctx = true;
        }
    }

    // 2. Peel alternating outer canonical `pi` (FType) binders & `->` Prop premises (Skolemization)
    let mut peeled_pi_types: Vec<FType> = Vec::new();
    let mut peeled_pi_names: Vec<Vec<String>> = Vec::new();
    let mut body = target_prop.clone();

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
                    let pi_idx = peeled_pi_types.len();
                    let names = enc.declare_ftype_consts(&format!("pi_{}", pi_idx), &ft)?;
                    peeled_pi_types.push(ft.clone());
                    peeled_pi_names.push(names.clone());
                    enc.local_vars.push((ft, names));
                    body = *cod;
                } else {
                    let cod_u = cod.unshift(1, 0);
                    if is_prop_syntax(&dom_w) {
                        let premise_s = enc.encode_prop(&dom_w)?;
                        enc.asserts.push(format!("(assert {})", premise_s));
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

    // 3. Assert negated remaining body
    let body_s = enc.encode_prop(&body)?;
    enc.asserts.push(format!("(assert (not {}))", body_s));

    // Collect model query variables (referenced ctx vars ascending, then peeled pi vars outer->inner)
    let mut query_vars: Vec<String> = Vec::new();
    let mut queried_ctxs: Vec<(usize, FType, Vec<String>)> = Vec::new();
    for (&j, (ft, names)) in &enc.ctx_vars {
        if referenced_ctxs.contains(&j) {
            for n in names {
                query_vars.push(n.clone());
            }
            queried_ctxs.push((j, ft.clone(), names.clone()));
        }
    }
    for names in &peeled_pi_names {
        for n in names {
            query_vars.push(n.clone());
        }
    }

    // 4. Assemble SMT-LIB2 script (include explicit :timeout and :rlimit so Z3_eval_smtlib2_string never hangs!)
    let mut script = String::new();
    script.push_str("(set-option :produce-models true)\n");
    script.push_str(&format!("(set-option :timeout {})\n", timeout_ms));
    script.push_str("(set-option :rlimit 1000000)\n");
    for d in &enc.decls {
        script.push_str(d);
        script.push('\n');
    }
    for a in &enc.asserts {
        script.push_str(a);
        script.push('\n');
    }
    script.push_str("(check-sat)\n");

    Ok(EncodedSmtQuery {
        script,
        query_vars,
        queried_ctxs,
        peeled_pi_types,
        peeled_pi_names,
        has_unencoded_ctx,
        used_uf: enc.used_uf,
    })
}

/// Solve `target_prop : Prop` via Z3 `O_SMT` (Spec Sections 4.8 & 5.5).
pub fn solve_smt(
    target_prop: &CoreTerm,
    lemmas: &BTreeMap<usize, Binding>,
    slots: &BTreeMap<usize, Binding>,
    ctx_types: &[CoreTerm],
    timeout_ms: u32,
) -> Result<SmtOutcome, ErrCode> {
    let encoded = encode_smt_query(target_prop, lemmas, slots, ctx_types, timeout_ms)?;
    let (status, model_text) = run_z3_check_and_model(&encoded.script, &encoded.query_vars, timeout_ms)?;

    match status.as_str() {
        "unsat" => Ok(SmtOutcome::Unsat),
        "sat" => {
            let vals = parse_get_value(&model_text);
            let mut wit = Vec::new();

            for (j, ft, names) in &encoded.queried_ctxs {
                let mut pos = 0;
                if let Some(v) = reconstruct_smt_fval(ft, names, &vals, &mut pos) {
                    wit.push(WitItem {
                        var: WitVar::Ctx(*j),
                        val: v.to_surface(),
                    });
                }
            }
            let m = encoded.peeled_pi_types.len();
            for (pi_idx, (ft, names)) in encoded
                .peeled_pi_types
                .iter()
                .zip(encoded.peeled_pi_names.iter())
                .enumerate()
            {
                let mut pos = 0;
                if let Some(v) = reconstruct_smt_fval(ft, names, &vals, &mut pos) {
                    wit.push(WitItem {
                        var: WitVar::Loc(m - 1 - pi_idx),
                        val: v.to_surface(),
                    });
                }
            }

            if !encoded.has_unencoded_ctx && !encoded.used_uf {
                Ok(SmtOutcome::Refuted {
                    wit,
                    peeled_pi_types: encoded.peeled_pi_types,
                })
            } else if !wit.is_empty() {
                Ok(SmtOutcome::Counterexample {
                    wit,
                    peeled_pi_types: encoded.peeled_pi_types,
                })
            } else {
                Err(ErrCode::Unsup)
            }
        }
        _ => Err(ErrCode::Fuel),
    }
}

fn smt_sort(ft: &FType) -> String {
    match ft {
        FType::Bool => "Bool".to_string(),
        FType::Nat | FType::Int => "Int".to_string(),
        FType::Bv(w) => format!("(_ BitVec {})", w),
        FType::Sig(_, _) => unreachable!("must flatten before smt_sort"),
    }
}

fn smt_int_lit(n: &BigInt) -> String {
    if n.is_negative() {
        format!("(- {})", n.magnitude())
    } else {
        n.magnitude().to_string()
    }
}

fn wrap_nested_lets(bindings: &[(String, String)], body: String) -> String {
    let mut cur = body;
    for (name, expr) in bindings.iter().rev() {
        cur = format!("(let (({} {})) {})", name, expr, cur);
    }
    cur
}

fn is_prop_syntax(t: &CoreTerm) -> bool {
    match t {
        CoreTerm::Bot
        | CoreTerm::Top
        | CoreTerm::And(_, _)
        | CoreTerm::Or(_, _)
        | CoreTerm::Not(_)
        | CoreTerm::Iff(_, _)
        | CoreTerm::Eq(_, _, _)
        | CoreTerm::Eqv(_, _, _, _)
        | CoreTerm::CmpProp(_, _, _, _)
        | CoreTerm::Ex(_, _) => true,
        CoreTerm::Pi(_, cod) | CoreTerm::Let(_, _, cod) => is_prop_syntax(cod),
        CoreTerm::Ite(_, th, _) => is_prop_syntax(th),
        _ => false,
    }
}

fn is_benign_inhabited(t: &CoreTerm) -> bool {
    if FType::from_core(t).is_some() {
        return true;
    }
    match t {
        CoreTerm::Top => true,
        CoreTerm::Sig(a, b) if !b.has_free_loc(0) => {
            is_benign_inhabited(a) && is_benign_inhabited(&b.unshift(1, 0))
        }
        _ => false,
    }
}

// ============================================================================
// Minimal S-Expression Parser for Z3 `(get-value (...))` output
// ============================================================================

#[derive(Debug, Clone)]
enum SExpr {
    Atom(String),
    List(Vec<SExpr>),
}

fn parse_sexprs(s: &str) -> Vec<SExpr> {
    let mut tokens = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
        } else if b == b'(' {
            tokens.push("(".to_string());
            i += 1;
        } else if b == b')' {
            tokens.push(")".to_string());
            i += 1;
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'(' && bytes[i] != b')' {
                i += 1;
            }
            tokens.push(s[start..i].to_string());
        }
    }
    let mut pos = 0;
    let mut out = Vec::new();
    while pos < tokens.len() {
        if let Some(e) = parse_one_sexpr(&tokens, &mut pos) {
            out.push(e);
        } else {
            break;
        }
    }
    out
}

fn parse_one_sexpr(tokens: &[String], pos: &mut usize) -> Option<SExpr> {
    let t = tokens.get(*pos)?;
    if t == "(" {
        *pos += 1;
        let mut items = Vec::new();
        while *pos < tokens.len() && tokens[*pos] != ")" {
            items.push(parse_one_sexpr(tokens, pos)?);
        }
        if *pos < tokens.len() && tokens[*pos] == ")" {
            *pos += 1;
        }
        Some(SExpr::List(items))
    } else if t == ")" {
        None
    } else {
        *pos += 1;
        Some(SExpr::Atom(t.clone()))
    }
}

fn parse_get_value(text: &str) -> BTreeMap<String, SExpr> {
    let mut map = BTreeMap::new();
    let exprs = parse_sexprs(text);
    for e in exprs {
        if let SExpr::List(pairs) = e {
            for p in pairs {
                if let SExpr::List(mut kv) = p {
                    if kv.len() == 2 {
                        if let SExpr::Atom(k) = kv.remove(0) {
                            map.insert(k, kv.remove(0));
                        }
                    }
                }
            }
        }
    }
    map
}

fn reconstruct_smt_fval(
    ft: &FType,
    names: &[String],
    vals: &BTreeMap<String, SExpr>,
    pos: &mut usize,
) -> Option<FVal> {
    match ft {
        FType::Sig(a, b) => {
            let va = reconstruct_smt_fval(a, names, vals, pos)?;
            let vb = reconstruct_smt_fval(b, names, vals, pos)?;
            Some(FVal::Pair(Box::new(va), Box::new(vb)))
        }
        leaf => {
            let name = names.get(*pos)?;
            *pos += 1;
            let sexpr = vals.get(name)?;
            parse_smt_scalar_val(leaf, sexpr)
        }
    }
}

fn parse_smt_scalar_val(ft: &FType, sexpr: &SExpr) -> Option<FVal> {
    match ft {
        FType::Bool => match sexpr {
            SExpr::Atom(s) if s == "true" => Some(FVal::Bool(true)),
            SExpr::Atom(s) if s == "false" => Some(FVal::Bool(false)),
            _ => None,
        },
        FType::Nat => {
            let n = parse_smt_bigint(sexpr)?;
            if n.is_negative() {
                None
            } else {
                Some(FVal::Nat(n.magnitude().clone()))
            }
        }
        FType::Int => Some(FVal::Int(parse_smt_bigint(sexpr)?)),
        FType::Bv(w) => {
            let v = parse_smt_bv(sexpr)?;
            Some(FVal::Bv(*w, v & bv_mask(*w)))
        }
        FType::Sig(_, _) => None,
    }
}

fn parse_smt_bigint(sexpr: &SExpr) -> Option<BigInt> {
    match sexpr {
        SExpr::Atom(s) => s.parse::<BigInt>().ok(),
        SExpr::List(items) if items.len() == 2 => {
            if let (SExpr::Atom(op), SExpr::Atom(num)) = (&items[0], &items[1]) {
                if op == "-" {
                    let mag = num.parse::<BigUint>().ok()?;
                    return Some(BigInt::from_biguint(Sign::Minus, mag));
                }
            }
            None
        }
        _ => None,
    }
}

fn parse_smt_bv(sexpr: &SExpr) -> Option<BigUint> {
    match sexpr {
        SExpr::Atom(s) => {
            if let Some(hex) = s.strip_prefix("#x") {
                BigUint::parse_bytes(hex.as_bytes(), 16)
            } else if let Some(bin) = s.strip_prefix("#b") {
                BigUint::parse_bytes(bin.as_bytes(), 2)
            } else {
                None
            }
        }
        SExpr::List(items) if items.len() == 3 => {
            // (_ bv123 32)
            if let (SExpr::Atom(u), SExpr::Atom(bv_n), SExpr::Atom(_w)) = (&items[0], &items[1], &items[2]) {
                if u == "_" {
                    if let Some(num) = bv_n.strip_prefix("bv") {
                        return BigUint::parse_bytes(num.as_bytes(), 10);
                    }
                }
            }
            None
        }
        _ => None,
    }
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
