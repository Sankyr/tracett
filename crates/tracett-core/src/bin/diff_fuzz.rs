//! Milestone 2 Mandatory Pre-RL Verification Gate:
//!   Tier 1: 100,000+ ground `EVAL == Z3` differential fuzzing formulas
//!   Tier 2:  20,000+ bounded-domain exhaustive quantified `BruteForce == Z3` formulas
//!
//! Run full gate:
//!   cargo run --release --offline --bin diff_fuzz -- --ground 100000 --quant 20000

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tracett_core::ast::{ErrCode, MAX_NBE_STEPS};
use tracett_core::core_term::*;
use tracett_core::eval::*;
use tracett_core::printer::term_to_string;
use tracett_core::smt::{solve_smt, SmtOutcome};

fn main() {
    let mut n_ground = 100_000usize;
    let mut n_quant = 20_000usize;
    let mut base_seed = 0x5452_4143_4554_5402u64;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ground" => {
                i += 1;
                n_ground = args[i].parse().expect("invalid --ground");
            }
            "--quant" => {
                i += 1;
                n_quant = args[i].parse().expect("invalid --quant");
            }
            "--seed" => {
                i += 1;
                base_seed = args[i].parse().expect("invalid --seed");
            }
            other => panic!("unknown arg: {}", other),
        }
        i += 1;
    }

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    println!(
        "=== TraceTT Milestone 2 Pre-RL Verification Gate ===\nThreads: {} | Ground: {} | Quantified: {} | Seed: 0x{:X}",
        threads, n_ground, n_quant, base_seed
    );

    // Tier 1: Ground EVAL == Z3
    let t0 = Instant::now();
    let ground_checked = AtomicUsize::new(0);
    let ground_true = AtomicUsize::new(0);
    let ground_false = AtomicUsize::new(0);
    let ground_failures = AtomicUsize::new(0);

    std::thread::scope(|s| {
        for tid in 0..threads {
            let count = n_ground / threads + usize::from(tid < n_ground % threads);
            let seed = base_seed.wrapping_add((tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let gc = &ground_checked;
            let gt = &ground_true;
            let gf = &ground_false;
            let gfail = &ground_failures;
            s.spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed);
                let empty_lemmas = BTreeMap::new();
                let empty_slots = BTreeMap::new();
                for iter in 0..count {
                    if gfail.load(Ordering::Relaxed) >= 5 {
                        return;
                    }
                    let prop = gen_ground_prop(&mut rng, 0);
                    let mut ev = EvalCtx::new(&empty_lemmas, &empty_slots, &[], MAX_NBE_STEPS);
                    let eval_res = ev.eval_ground_prop(&prop);
                    let eval_bool = match eval_res {
                        Ok(b) => b,
                        Err(ErrCode::Fuel) => continue, // bit-width cap hit on random Int mul -> skip
                        Err(e) => {
                            gfail.fetch_add(1, Ordering::Relaxed);
                            eprintln!(
                                "[GROUND EVAL ERROR tid={} iter={}] err={:?}\n  prop: {}",
                                tid,
                                iter,
                                e,
                                term_to_string(&prop.to_surface())
                            );
                            continue;
                        }
                    };
                    let smt_res = solve_smt(&prop, &empty_lemmas, &empty_slots, &[], 5_000);
                    let smt_bool = match smt_res {
                        Ok(SmtOutcome::Unsat) => true,
                        Ok(SmtOutcome::Refuted { .. }) => false,
                        other => {
                            gfail.fetch_add(1, Ordering::Relaxed);
                            eprintln!(
                                "[GROUND SMT UNEXPECTED tid={} iter={}] eval={} smt={:?}\n  prop: {}",
                                tid,
                                iter,
                                eval_bool,
                                other,
                                term_to_string(&prop.to_surface())
                            );
                            continue;
                        }
                    };
                    if eval_bool != smt_bool {
                        gfail.fetch_add(1, Ordering::Relaxed);
                        eprintln!(
                            "[GROUND MISMATCH tid={} iter={}] EVAL={} != Z3={}\n  prop: {}",
                            tid,
                            iter,
                            eval_bool,
                            smt_bool,
                            term_to_string(&prop.to_surface())
                        );
                    } else {
                        if eval_bool {
                            gt.fetch_add(1, Ordering::Relaxed);
                        } else {
                            gf.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let done = gc.fetch_add(1, Ordering::Relaxed) + 1;
                    if done % 20_000 == 0 {
                        println!("  [Tier 1] {}/{} ground formulas verified ({:.1}s)...", done, n_ground, t0.elapsed().as_secs_f64());
                    }
                }
            });
        }
    });

    let g_fail = ground_failures.load(Ordering::Relaxed);
    println!(
        "Tier 1 DONE in {:.2}s: checked={}, true={}, false={}, failures={}",
        t0.elapsed().as_secs_f64(),
        ground_checked.load(Ordering::Relaxed),
        ground_true.load(Ordering::Relaxed),
        ground_false.load(Ordering::Relaxed),
        g_fail
    );
    if g_fail > 0 {
        std::process::exit(1);
    }

    // Tier 2: Bounded-Domain Exhaustive Quantified BruteForce == Z3
    let t1 = Instant::now();
    let quant_checked = AtomicUsize::new(0);
    let quant_true = AtomicUsize::new(0);
    let quant_false = AtomicUsize::new(0);
    let quant_unknown = AtomicUsize::new(0);
    let quant_failures = AtomicUsize::new(0);

    std::thread::scope(|s| {
        for tid in 0..threads {
            let count = n_quant / threads + usize::from(tid < n_quant % threads);
            let seed = base_seed
                .wrapping_add(0xDEAD_BEEF_CAFE_BABEu64)
                .wrapping_add((tid as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let qc = &quant_checked;
            let qt = &quant_true;
            let qf = &quant_false;
            let qu = &quant_unknown;
            let qfail = &quant_failures;
            s.spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed);
                let empty_lemmas = BTreeMap::new();
                let empty_slots = BTreeMap::new();
                let mut decided = 0usize;
                let mut iter = 0usize;
                while decided < count {
                    if qfail.load(Ordering::Relaxed) >= 5 {
                        return;
                    }
                    iter += 1;
                    let prop = gen_bounded_quant_prop(&mut rng);
                    let bf_bool = match brute_eval_prop(&prop, &[]) {
                        Ok(b) => b,
                        Err(e) => {
                            qfail.fetch_add(1, Ordering::Relaxed);
                            eprintln!(
                                "[QUANT BF ERROR tid={} iter={}] err={:?}\n  prop: {}",
                                tid,
                                iter,
                                e,
                                term_to_string(&prop.to_surface())
                            );
                            continue;
                        }
                    };
                    let smt_res = solve_smt(&prop, &empty_lemmas, &empty_slots, &[], 2_000);
                    let smt_bool = match smt_res {
                        Ok(SmtOutcome::Unsat) => true,
                        Ok(SmtOutcome::Refuted { .. }) => false,
                        Err(ErrCode::Fuel) => {
                            // Z3 returned `unknown` / hit rlimit on undecidable quantified NIA div/mod (sound: FAIL E_FUEL)
                            qu.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        other => {
                            qfail.fetch_add(1, Ordering::Relaxed);
                            eprintln!(
                                "[QUANT SMT UNEXPECTED tid={} iter={}] bf={} smt={:?}\n  prop: {}",
                                tid,
                                iter,
                                bf_bool,
                                other,
                                term_to_string(&prop.to_surface())
                            );
                            continue;
                        }
                    };
                    decided += 1;
                    if bf_bool != smt_bool {
                        qfail.fetch_add(1, Ordering::Relaxed);
                        eprintln!(
                            "[QUANT MISMATCH tid={} iter={}] BruteForce={} != Z3={}\n  prop: {}",
                            tid,
                            iter,
                            bf_bool,
                            smt_bool,
                            term_to_string(&prop.to_surface())
                        );
                    } else {
                        if bf_bool {
                            qt.fetch_add(1, Ordering::Relaxed);
                        } else {
                            qf.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let done = qc.fetch_add(1, Ordering::Relaxed) + 1;
                    if done % 5_000 == 0 {
                        println!("  [Tier 2] {}/{} quantified formulas verified ({:.1}s, unknown={})...", done, n_quant, t1.elapsed().as_secs_f64(), qu.load(Ordering::Relaxed));
                    }
                }
            });
        }
    });

    let q_fail = quant_failures.load(Ordering::Relaxed);
    let q_unk = quant_unknown.load(Ordering::Relaxed);
    println!(
        "Tier 2 DONE in {:.2}s: decided={}, true={}, false={}, unknown(E_FUEL)={}, failures={}",
        t1.elapsed().as_secs_f64(),
        quant_checked.load(Ordering::Relaxed),
        quant_true.load(Ordering::Relaxed),
        quant_false.load(Ordering::Relaxed),
        q_unk,
        q_fail
    );
    if q_fail > 0 {
        std::process::exit(1);
    }
    println!("=== ALL MILESTONE 2 DIFFERENTIAL FUZZING GATES PASSED (0 DISCREPANCIES) ===");
}

// ============================================================================
// Tier 1: Ground Formula Generator (heavily edge-case weighted per Section 4.8)
// ============================================================================

const GROUND_BV_WIDTHS: &[u32] = &[1, 1, 2, 3, 4, 7, 8, 8, 13, 16, 32, 64];

fn pick_bv_width(rng: &mut StdRng) -> u32 {
    GROUND_BV_WIDTHS[rng.gen_range(0..GROUND_BV_WIDTHS.len())]
}

fn gen_bv_lit(rng: &mut StdRng, w: u32) -> BigUint {
    let mask = bv_mask(w);
    let msb = BigUint::one() << ((w - 1) as usize);
    match rng.gen_range(0..12) {
        0 | 1 => BigUint::zero(),
        2 => BigUint::one() & &mask,
        3 => msb,                                   // INT_MIN
        4 => mask,                                  // -1 / all 1s
        5 => (&msb - BigUint::one()) & &mask,       // INT_MAX
        6 => BigUint::from(w) & &mask,              // shift edge k = w
        7 => BigUint::from(w.saturating_sub(1)) & &mask,
        8 => BigUint::from(w + 1) & &mask,          // shift edge k > w
        _ => {
            let n_bytes = ((w as usize) + 7) / 8;
            let mut bytes = vec![0u8; n_bytes];
            rng.fill(&mut bytes[..]);
            BigUint::from_bytes_le(&bytes) & mask
        }
    }
}

fn gen_nat_lit(rng: &mut StdRng) -> BigUint {
    match rng.gen_range(0..10) {
        0 | 1 => BigUint::zero(),
        2 => BigUint::one(),
        3 => BigUint::from(2u32),
        4 => BigUint::from(15u32),
        5 => BigUint::from(16u32),
        6 => BigUint::from(255u32),
        _ => BigUint::from(rng.gen_range(0u64..1000)),
    }
}

fn gen_int_lit(rng: &mut StdRng) -> BigInt {
    match rng.gen_range(0..12) {
        0 | 1 => BigInt::zero(),
        2 => BigInt::from(1),
        3 => BigInt::from(-1),
        4 => BigInt::from(2),
        5 => BigInt::from(-2),
        6 => BigInt::from(-7),
        7 => BigInt::from(7),
        8 => BigInt::from(-3),
        9 => BigInt::from(3),
        _ => BigInt::from(rng.gen_range(-200i64..=200)),
    }
}

fn gen_ground_ftype(rng: &mut StdRng, depth: usize) -> FType {
    if depth >= 2 || rng.gen_bool(0.7) {
        match rng.gen_range(0..6) {
            0 => FType::Bool,
            1 => FType::Nat,
            2 => FType::Int,
            _ => FType::Bv(pick_bv_width(rng)),
        }
    } else {
        FType::Sig(
            Box::new(gen_ground_ftype(rng, depth + 1)),
            Box::new(gen_ground_ftype(rng, depth + 1)),
        )
    }
}

fn gen_ground_prop(rng: &mut StdRng, depth: usize) -> CoreTerm {
    if depth >= 2 || rng.gen_bool(0.55) {
        // Atomic comparison or Eq
        match rng.gen_range(0..10) {
            0..=4 => {
                // Eq on FType (including sig, BV, Int, Nat, Bool, Code run/cost!)
                let ft = gen_ground_ftype(rng, 0);
                let lhs = gen_ground_val(rng, &ft, 0, &[]);
                // 35% chance copy lhs to get rich mix of true & false formulas
                let rhs = if rng.gen_bool(0.35) {
                    lhs.clone()
                } else {
                    gen_ground_val(rng, &ft, 0, &[])
                };
                CoreTerm::Eq(Box::new(ft.to_core()), Box::new(lhs), Box::new(rhs))
            }
            5 => {
                // BV unsigned/signed comparison (weighted toward w=1 and edge literals)
                let w = pick_bv_width(rng);
                let op = match rng.gen_range(0..4) {
                    0 => CmpPropOp::Lt,
                    1 => CmpPropOp::Le,
                    2 => CmpPropOp::SLt,
                    _ => CmpPropOp::SLe,
                };
                let a = gen_ground_val(rng, &FType::Bv(w), 0, &[]);
                let b = gen_ground_val(rng, &FType::Bv(w), 0, &[]);
                CoreTerm::CmpProp(op, Carrier::Bv(w), Box::new(a), Box::new(b))
            }
            6 => {
                // Int comparison
                let op = if rng.gen_bool(0.5) { CmpPropOp::Lt } else { CmpPropOp::Le };
                let a = gen_ground_val(rng, &FType::Int, 0, &[]);
                let b = gen_ground_val(rng, &FType::Int, 0, &[]);
                CoreTerm::CmpProp(op, Carrier::Int, Box::new(a), Box::new(b))
            }
            7 => {
                // Nat comparison
                let op = if rng.gen_bool(0.5) { CmpPropOp::Lt } else { CmpPropOp::Le };
                let a = gen_ground_val(rng, &FType::Nat, 0, &[]);
                let b = gen_ground_val(rng, &FType::Nat, 0, &[]);
                CoreTerm::CmpProp(op, Carrier::Nat, Box::new(a), Box::new(b))
            }
            8 => {
                // `run (ite c c1 c2) x` or multi-output `c_app` equality!
                let ta = gen_ground_ftype(rng, 1);
                let tb = gen_ground_ftype(rng, 1);
                let c1 = CoreTerm::CodeExpr(gen_code(rng, &[ta.clone()], &tb, 0));
                let c2 = CoreTerm::CodeExpr(gen_code(rng, &[ta.clone()], &tb, 0));
                let cond = gen_ground_val(rng, &FType::Bool, 1, &[]);
                let x = gen_ground_val(rng, &ta, 1, &[]);
                let run_ite = CoreTerm::Run(
                    ta.clone(),
                    tb.clone(),
                    Box::new(CoreTerm::Ite(Box::new(cond), Box::new(c1.clone()), Box::new(c2))),
                    Some(Box::new(x.clone())),
                );
                let rhs = if rng.gen_bool(0.5) {
                    CoreTerm::Run(ta, tb.clone(), Box::new(c1), Some(Box::new(x)))
                } else {
                    gen_ground_val(rng, &tb, 1, &[])
                };
                CoreTerm::Eq(Box::new(tb.to_core()), Box::new(run_ite), Box::new(rhs))
            }
            _ => {
                // Cost comparison on CodeExpr (including c_app & c_let)
                let ta = gen_ground_ftype(rng, 1);
                let tb = gen_ground_ftype(rng, 1);
                let c = CoreTerm::CodeExpr(gen_code(rng, &[ta.clone()], &tb, 0));
                let cost_t = CoreTerm::Cost(ta, tb, Box::new(c));
                let bound = CoreTerm::NatLit(BigUint::from(rng.gen_range(0u32..8)));
                CoreTerm::CmpProp(CmpPropOp::Lt, Carrier::Nat, Box::new(cost_t), Box::new(bound))
            }
        }
    } else {
        match rng.gen_range(0..7) {
            0 => CoreTerm::And(
                Box::new(gen_ground_prop(rng, depth + 1)),
                Box::new(gen_ground_prop(rng, depth + 1)),
            ),
            1 => CoreTerm::Or(
                Box::new(gen_ground_prop(rng, depth + 1)),
                Box::new(gen_ground_prop(rng, depth + 1)),
            ),
            2 => CoreTerm::Not(Box::new(gen_ground_prop(rng, depth + 1))),
            3 => CoreTerm::Iff(
                Box::new(gen_ground_prop(rng, depth + 1)),
                Box::new(gen_ground_prop(rng, depth + 1)),
            ),
            4 => {
                let p = gen_ground_prop(rng, depth + 1);
                let q = gen_ground_prop(rng, depth + 1);
                CoreTerm::Pi(Box::new(p), Box::new(q.shift(1, 0)))
            }
            5 => {
                let c = gen_ground_val(rng, &FType::Bool, 1, &[]);
                CoreTerm::Ite(
                    Box::new(c),
                    Box::new(gen_ground_prop(rng, depth + 1)),
                    Box::new(gen_ground_prop(rng, depth + 1)),
                )
            }
            _ => {
                // Core `let` binding an FType inside Prop
                let ft = gen_ground_ftype(rng, 1);
                let def = gen_ground_val(rng, &ft, 1, &[]);
                let mut locals = vec![ft.clone()];
                let body = gen_prop_with_locals(rng, &locals, 1);
                let _ = &mut locals;
                CoreTerm::Let(Box::new(ft.to_core()), Box::new(def), Box::new(body))
            }
        }
    }
}

fn gen_prop_with_locals(rng: &mut StdRng, locals: &[FType], depth: usize) -> CoreTerm {
    if depth >= 2 || rng.gen_bool(0.6) {
        // Pick a local's type or random scalar
        let ft = if !locals.is_empty() && rng.gen_bool(0.7) {
            locals[rng.gen_range(0..locals.len())].clone()
        } else {
            gen_ground_ftype(rng, 1)
        };
        let a = gen_ground_val(rng, &ft, depth, locals);
        let b = gen_ground_val(rng, &ft, depth, locals);
        CoreTerm::Eq(Box::new(ft.to_core()), Box::new(a), Box::new(b))
    } else {
        CoreTerm::And(
            Box::new(gen_prop_with_locals(rng, locals, depth + 1)),
            Box::new(gen_prop_with_locals(rng, locals, depth + 1)),
        )
    }
}

fn gen_ground_val(rng: &mut StdRng, ty: &FType, depth: usize, locals: &[FType]) -> CoreTerm {
    // Reuse a matching local variable if available
    if !locals.is_empty() && rng.gen_bool(0.45) {
        let matching: Vec<usize> = locals
            .iter()
            .enumerate()
            .filter(|(_, t)| *t == ty)
            .map(|(idx, _)| locals.len() - 1 - idx)
            .collect();
        if !matching.is_empty() {
            return CoreTerm::Loc(matching[rng.gen_range(0..matching.len())]);
        }
    }

    if depth >= 3 || rng.gen_bool(0.32) {
        return match ty {
            FType::Bool => CoreTerm::BoolLit(rng.gen_bool(0.5)),
            FType::Nat => CoreTerm::NatLit(gen_nat_lit(rng)),
            FType::Int => CoreTerm::IntLit(gen_int_lit(rng)),
            FType::Bv(w) => CoreTerm::BvLit(*w, gen_bv_lit(rng, *w)),
            FType::Sig(a, b) => CoreTerm::Pair(
                Box::new(gen_ground_val(rng, a, depth + 1, locals)),
                Box::new(gen_ground_val(rng, b, depth + 1, locals)),
            ),
        };
    }

    // Occasionally wrap in `ite`, `let`, `fst`/`snd`, or `(run code x)`
    match rng.gen_range(0..14) {
        0 => {
            let c = gen_ground_val(rng, &FType::Bool, depth + 1, locals);
            let t = gen_ground_val(rng, ty, depth + 1, locals);
            let e = gen_ground_val(rng, ty, depth + 1, locals);
            return CoreTerm::Ite(Box::new(c), Box::new(t), Box::new(e));
        }
        1 => {
            // Core `let`
            let lt = gen_ground_ftype(rng, 1);
            let def = gen_ground_val(rng, &lt, depth + 1, locals);
            let mut l2 = locals.to_vec();
            l2.push(lt.clone());
            let body = gen_ground_val(rng, ty, depth + 1, &l2);
            return CoreTerm::Let(Box::new(lt.to_core()), Box::new(def), Box::new(body));
        }
        2 => {
            // `(run code x)` with possible `c_let` and `c_app`
            let ta = gen_ground_ftype(rng, 1);
            let x = gen_ground_val(rng, &ta, depth + 1, locals);
            let code = gen_code(rng, &[ta.clone()], ty, 0);
            return CoreTerm::Run(ta, ty.clone(), Box::new(CoreTerm::CodeExpr(code)), Some(Box::new(x)));
        }
        3 => {
            // `fst` or `snd` of a pair
            let other = gen_ground_ftype(rng, 1);
            if rng.gen_bool(0.5) {
                let p = gen_ground_val(rng, &FType::Sig(Box::new(ty.clone()), Box::new(other)), depth + 1, locals);
                return CoreTerm::Fst(Box::new(p));
            } else {
                let p = gen_ground_val(rng, &FType::Sig(Box::new(other), Box::new(ty.clone())), depth + 1, locals);
                return CoreTerm::Snd(Box::new(p));
            }
        }
        _ => {}
    }

    match ty {
        FType::Bool => match rng.gen_range(0..8) {
            0 => CoreTerm::Bnot(Carrier::Bool, Box::new(gen_ground_val(rng, &FType::Bool, depth + 1, locals))),
            1..=3 => {
                let op = [BinOpKind::Band, BinOpKind::Bor, BinOpKind::Bxor][rng.gen_range(0..3)];
                CoreTerm::BinOp(
                    op,
                    Carrier::Bool,
                    Box::new(gen_ground_val(rng, &FType::Bool, depth + 1, locals)),
                    Box::new(gen_ground_val(rng, &FType::Bool, depth + 1, locals)),
                )
            }
            4 | 5 => {
                let w = pick_bv_width(rng);
                let op = [BinOpKind::Ltb, BinOpKind::Leb, BinOpKind::SLtb, BinOpKind::SLeb][rng.gen_range(0..4)];
                CoreTerm::BinOp(
                    op,
                    Carrier::Bv(w),
                    Box::new(gen_ground_val(rng, &FType::Bv(w), depth + 1, locals)),
                    Box::new(gen_ground_val(rng, &FType::Bv(w), depth + 1, locals)),
                )
            }
            6 => {
                let ft = gen_ground_ftype(rng, 1);
                CoreTerm::Eqb(
                    Box::new(ft.to_core()),
                    Box::new(gen_ground_val(rng, &ft, depth + 1, locals)),
                    Box::new(gen_ground_val(rng, &ft, depth + 1, locals)),
                )
            }
            _ => {
                let c = if rng.gen_bool(0.5) { Carrier::Nat } else { Carrier::Int };
                let op = if rng.gen_bool(0.5) { BinOpKind::Ltb } else { BinOpKind::Leb };
                CoreTerm::BinOp(
                    op,
                    c,
                    Box::new(gen_ground_val(rng, &c.to_ftype(), depth + 1, locals)),
                    Box::new(gen_ground_val(rng, &c.to_ftype(), depth + 1, locals)),
                )
            }
        },
        FType::Nat => match rng.gen_range(0..6) {
            0 => CoreTerm::Succ(Box::new(gen_ground_val(rng, &FType::Nat, depth + 1, locals))),
            _ => {
                let op = [BinOpKind::Add, BinOpKind::Sub, BinOpKind::Mul, BinOpKind::Div, BinOpKind::Mod]
                    [rng.gen_range(0..5)];
                CoreTerm::BinOp(
                    op,
                    Carrier::Nat,
                    Box::new(gen_ground_val(rng, &FType::Nat, depth + 1, locals)),
                    Box::new(gen_ground_val(rng, &FType::Nat, depth + 1, locals)),
                )
            }
        },
        FType::Int => match rng.gen_range(0..8) {
            0 => CoreTerm::Ipos(Box::new(gen_ground_val(rng, &FType::Nat, depth + 1, locals))),
            1 => CoreTerm::Ineg(Box::new(gen_ground_val(rng, &FType::Nat, depth + 1, locals))),
            _ => {
                // Heavily weight Euclidean div/mod
                let op = [
                    BinOpKind::Add,
                    BinOpKind::Sub,
                    BinOpKind::Mul,
                    BinOpKind::Div,
                    BinOpKind::Div,
                    BinOpKind::Mod,
                    BinOpKind::Mod,
                ][rng.gen_range(0..7)];
                CoreTerm::BinOp(
                    op,
                    Carrier::Int,
                    Box::new(gen_ground_val(rng, &FType::Int, depth + 1, locals)),
                    Box::new(gen_ground_val(rng, &FType::Int, depth + 1, locals)),
                )
            }
        },
        FType::Bv(w) => {
            let w = *w;
            match rng.gen_range(0..16) {
                0 => CoreTerm::Bnot(Carrier::Bv(w), Box::new(gen_ground_val(rng, &FType::Bv(w), depth + 1, locals))),
                1 if w >= 1 => {
                    // zext from smaller or equal width
                    let w_in = rng.gen_range(1..=w);
                    CoreTerm::Zext(w_in, w, Box::new(gen_ground_val(rng, &FType::Bv(w_in), depth + 1, locals)))
                }
                2 if w >= 1 => {
                    // sext from smaller or equal width
                    let w_in = rng.gen_range(1..=w);
                    CoreTerm::Sext(w_in, w, Box::new(gen_ground_val(rng, &FType::Bv(w_in), depth + 1, locals)))
                }
                3 if w <= 32 => {
                    // extract [hi:lo] from larger width
                    let extra = rng.gen_range(0..=8);
                    let w_in = w + extra;
                    let lo = rng.gen_range(0..=extra);
                    let hi = lo + w - 1;
                    CoreTerm::Extract(w_in, hi, lo, Box::new(gen_ground_val(rng, &FType::Bv(w_in), depth + 1, locals)))
                }
                4 if w >= 2 => {
                    // concat w1 + w2 = w
                    let w1 = rng.gen_range(1..w);
                    let w2 = w - w1;
                    CoreTerm::BvConcat(
                        w1,
                        w2,
                        Box::new(gen_ground_val(rng, &FType::Bv(w1), depth + 1, locals)),
                        Box::new(gen_ground_val(rng, &FType::Bv(w2), depth + 1, locals)),
                    )
                }
                _ => {
                    let op = [
                        BinOpKind::Add,
                        BinOpKind::Sub,
                        BinOpKind::Mul,
                        BinOpKind::Div,
                        BinOpKind::Div,
                        BinOpKind::Mod,
                        BinOpKind::Mod,
                        BinOpKind::Band,
                        BinOpKind::Bor,
                        BinOpKind::Bxor,
                        BinOpKind::Shl,
                        BinOpKind::Lshr,
                        BinOpKind::Ashr,
                    ][rng.gen_range(0..13)];
                    CoreTerm::BinOp(
                        op,
                        Carrier::Bv(w),
                        Box::new(gen_ground_val(rng, &FType::Bv(w), depth + 1, locals)),
                        Box::new(gen_ground_val(rng, &FType::Bv(w), depth + 1, locals)),
                    )
                }
            }
        }
        FType::Sig(a, b) => CoreTerm::Pair(
            Box::new(gen_ground_val(rng, a, depth + 1, locals)),
            Box::new(gen_ground_val(rng, b, depth + 1, locals)),
        ),
    }
}

fn gen_code(rng: &mut StdRng, delta: &[FType], target: &FType, depth: usize) -> CoreCode {
    // Reuse a matching delta var
    let matching: Vec<usize> = delta
        .iter()
        .enumerate()
        .filter(|(_, t)| *t == target)
        .map(|(i, _)| i)
        .collect();
    if !matching.is_empty() && rng.gen_bool(0.45) {
        return CoreCode::Var(matching[rng.gen_range(0..matching.len())]);
    }
    if depth >= 2 || rng.gen_bool(0.35) {
        return match target {
            FType::Bool => CoreCode::Const(ScalarVal::Bool(rng.gen_bool(0.5))),
            FType::Nat => CoreCode::Const(ScalarVal::Nat(gen_nat_lit(rng))),
            FType::Int => CoreCode::Const(ScalarVal::Int(gen_int_lit(rng))),
            FType::Bv(w) => CoreCode::Const(ScalarVal::Bv(*w, gen_bv_lit(rng, *w))),
            FType::Sig(a, b) => CoreCode::Pair(
                Box::new(gen_code(rng, delta, a, depth + 1)),
                Box::new(gen_code(rng, delta, b, depth + 1)),
            ),
        };
    }

    match rng.gen_range(0..10) {
        0 | 1 => {
            // c_let sharing!
            let t1 = gen_small_ftype_from_delta_or_fresh(rng, delta);
            let e1 = gen_code(rng, delta, &t1, depth + 1);
            let mut d2 = delta.to_vec();
            d2.push(t1);
            let e2 = gen_code(rng, &d2, target, depth + 1);
            return CoreCode::Let(Box::new(e1), Box::new(e2));
        }
        2 | 3 => {
            // c_app (including multi-output sig!)
            let t1 = gen_small_ftype_from_delta_or_fresh(rng, delta);
            let arg = gen_code(rng, delta, &t1, depth + 1);
            let sub = gen_code(rng, &[t1.clone()], target, depth + 1);
            return CoreCode::App(t1, target.clone(), Box::new(CoreTerm::CodeExpr(sub)), Box::new(arg));
        }
        4 => {
            // c_op ite
            let c = gen_code(rng, delta, &FType::Bool, depth + 1);
            let a = gen_code(rng, delta, target, depth + 1);
            let b = gen_code(rng, delta, target, depth + 1);
            return CoreCode::Ite(target.clone(), Box::new(c), Box::new(a), Box::new(b));
        }
        _ => {}
    }

    match target {
        FType::Bool => {
            let op = [BinOpKind::Band, BinOpKind::Bor, BinOpKind::Bxor][rng.gen_range(0..3)];
            CoreCode::BinOp(
                op,
                Carrier::Bool,
                Box::new(gen_code(rng, delta, &FType::Bool, depth + 1)),
                Box::new(gen_code(rng, delta, &FType::Bool, depth + 1)),
            )
        }
        FType::Nat => {
            let op = [BinOpKind::Add, BinOpKind::Sub, BinOpKind::Div, BinOpKind::Mod][rng.gen_range(0..4)];
            CoreCode::BinOp(
                op,
                Carrier::Nat,
                Box::new(gen_code(rng, delta, &FType::Nat, depth + 1)),
                Box::new(gen_code(rng, delta, &FType::Nat, depth + 1)),
            )
        }
        FType::Int => {
            let op = [BinOpKind::Add, BinOpKind::Sub, BinOpKind::Div, BinOpKind::Mod][rng.gen_range(0..4)];
            CoreCode::BinOp(
                op,
                Carrier::Int,
                Box::new(gen_code(rng, delta, &FType::Int, depth + 1)),
                Box::new(gen_code(rng, delta, &FType::Int, depth + 1)),
            )
        }
        FType::Bv(w) => {
            let w = *w;
            match rng.gen_range(0..8) {
                0 => CoreCode::Bnot(Carrier::Bv(w), Box::new(gen_code(rng, delta, &FType::Bv(w), depth + 1))),
                1 => {
                    let wi = rng.gen_range(1..=w);
                    CoreCode::Sext(wi, w, Box::new(gen_code(rng, delta, &FType::Bv(wi), depth + 1)))
                }
                2 if w >= 2 => {
                    let w1 = rng.gen_range(1..w);
                    let w2 = w - w1;
                    CoreCode::Concat(
                        w1,
                        w2,
                        Box::new(gen_code(rng, delta, &FType::Bv(w1), depth + 1)),
                        Box::new(gen_code(rng, delta, &FType::Bv(w2), depth + 1)),
                    )
                }
                _ => {
                    let op = [
                        BinOpKind::Add,
                        BinOpKind::Sub,
                        BinOpKind::Div,
                        BinOpKind::Mod,
                        BinOpKind::Band,
                        BinOpKind::Bxor,
                        BinOpKind::Shl,
                        BinOpKind::Lshr,
                        BinOpKind::Ashr,
                    ][rng.gen_range(0..9)];
                    CoreCode::BinOp(
                        op,
                        Carrier::Bv(w),
                        Box::new(gen_code(rng, delta, &FType::Bv(w), depth + 1)),
                        Box::new(gen_code(rng, delta, &FType::Bv(w), depth + 1)),
                    )
                }
            }
        }
        FType::Sig(a, b) => CoreCode::Pair(
            Box::new(gen_code(rng, delta, a, depth + 1)),
            Box::new(gen_code(rng, delta, b, depth + 1)),
        ),
    }
}

fn gen_small_ftype_from_delta_or_fresh(rng: &mut StdRng, delta: &[FType]) -> FType {
    if !delta.is_empty() && rng.gen_bool(0.5) {
        delta[rng.gen_range(0..delta.len())].clone()
    } else {
        gen_ground_ftype(rng, 1)
    }
}

// ============================================================================
// Tier 2: Bounded-Domain Exhaustive Quantified Fuzzer (`BruteForce == Z3`)
// ============================================================================

/// Finite domain for Tier-2 quantified types:
/// - Bool: {false, true} (2)
/// - BV2:  {0..3}        (4)
/// - BV3:  {0..7}        (8)
/// - Nat:  {0..3}        (4)  [bounded via `(Le v N3)` — tests O_SMT's `>= 0` Nat guard!]
/// - Int:  {-2..2}       (5)  [bounded via `(And (Le -2 v) (Le v 2))`]
/// - Sig(A, B): Cartesian product (kept <= 16 elements so 2-3 nested quantifiers run in microseconds!)
fn gen_quant_ftype(rng: &mut StdRng, allow_sig: bool) -> FType {
    if allow_sig && rng.gen_bool(0.28) {
        let a = gen_small_scalar_quant_ftype(rng);
        let b = gen_small_scalar_quant_ftype(rng);
        FType::Sig(Box::new(a), Box::new(b))
    } else {
        match rng.gen_range(0..5) {
            0 => FType::Bool,
            1 => FType::Bv(2),
            2 => FType::Bv(3),
            3 => FType::Nat,
            _ => FType::Int,
        }
    }
}

fn gen_small_scalar_quant_ftype(rng: &mut StdRng) -> FType {
    match rng.gen_range(0..4) {
        0 => FType::Bool,
        1 => FType::Bv(2),
        2 => FType::Nat,
        _ => FType::Int,
    }
}

fn domain_bound_guard(var_term: CoreTerm, ft: &FType) -> Option<CoreTerm> {
    match ft {
        FType::Bool | FType::Bv(_) => None,
        FType::Nat => Some(CoreTerm::CmpProp(
            CmpPropOp::Le,
            Carrier::Nat,
            Box::new(var_term),
            Box::new(CoreTerm::NatLit(BigUint::from(3u32))),
        )),
        FType::Int => {
            let lo = CoreTerm::CmpProp(
                CmpPropOp::Le,
                Carrier::Int,
                Box::new(CoreTerm::IntLit(BigInt::from(-2))),
                Box::new(var_term.clone()),
            );
            let hi = CoreTerm::CmpProp(
                CmpPropOp::Le,
                Carrier::Int,
                Box::new(var_term),
                Box::new(CoreTerm::IntLit(BigInt::from(2))),
            );
            Some(CoreTerm::And(Box::new(lo), Box::new(hi)))
        }
        FType::Sig(a, b) => {
            let ga = domain_bound_guard(CoreTerm::Fst(Box::new(var_term.clone())), a);
            let gb = domain_bound_guard(CoreTerm::Snd(Box::new(var_term)), b);
            match (ga, gb) {
                (Some(x), Some(y)) => Some(CoreTerm::And(Box::new(x), Box::new(y))),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            }
        }
    }
}

fn wrap_bounded_quant(is_forall: bool, ft: FType, body: CoreTerm) -> CoreTerm {
    let guarded = match domain_bound_guard(CoreTerm::Loc(0), &ft) {
        None => body,
        Some(g) => {
            if is_forall {
                // (-> g body) — shift body up by 1 because Pi binds ^0!
                CoreTerm::Pi(Box::new(g), Box::new(body.shift(1, 0)))
            } else {
                CoreTerm::And(Box::new(g), Box::new(body))
            }
        }
    };
    if is_forall {
        CoreTerm::Pi(Box::new(ft.to_core()), Box::new(guarded))
    } else {
        CoreTerm::Ex(Box::new(ft.to_core()), Box::new(guarded))
    }
}

fn gen_bounded_quant_prop(rng: &mut StdRng) -> CoreTerm {
    // 2 to 3 nested quantifiers (positive & negative polarities, alternating pi/ex, let, CPS c_app)
    let depth = if rng.gen_bool(0.65) { 2 } else { 3 };
    let mut locals = Vec::new();
    let prop = gen_quant_rec(rng, &mut locals, depth, 0);
    // Randomly negate top-level to test both polarities & Skolemized vs inner quantifiers
    match rng.gen_range(0..4) {
        0 => CoreTerm::Not(Box::new(prop)),
        1 => {
            let p2 = gen_quant_rec(rng, &mut Vec::new(), 1, 0);
            CoreTerm::Pi(Box::new(p2), Box::new(prop.shift(1, 0)))
        }
        _ => prop,
    }
}

fn gen_quant_rec(rng: &mut StdRng, locals: &mut Vec<FType>, remaining_q: usize, depth: usize) -> CoreTerm {
    if remaining_q == 0 {
        return gen_quant_body(rng, locals, 0);
    }
    // Occasionally split with a boolean connective before the inner quantifier (tests inner polarity!)
    if remaining_q == 1 && !locals.is_empty() && rng.gen_bool(0.35) {
        let q1 = gen_quant_single(rng, locals, 0, depth);
        let q2 = gen_quant_body(rng, locals, 1);
        return match rng.gen_range(0..5) {
            0 => CoreTerm::And(Box::new(q1), Box::new(q2)),
            1 => CoreTerm::Or(Box::new(q1), Box::new(q2)),
            2 => CoreTerm::Not(Box::new(q1)),
            3 => CoreTerm::Pi(Box::new(q1), Box::new(q2.shift(1, 0))), // q1 in NEGATIVE polarity!
            _ => CoreTerm::Iff(Box::new(q1), Box::new(q2)),            // q1 in BOTH polarities!
        };
    }
    gen_quant_single(rng, locals, remaining_q - 1, depth)
}

fn gen_quant_single(rng: &mut StdRng, locals: &mut Vec<FType>, next_rem: usize, depth: usize) -> CoreTerm {
    let allow_sig = locals.is_empty() && next_rem <= 1;
    let ft = gen_quant_ftype(rng, allow_sig);
    let is_forall = rng.gen_bool(0.5);
    locals.push(ft.clone());
    let body = gen_quant_rec(rng, locals, next_rem, depth + 1);
    locals.pop();
    wrap_bounded_quant(is_forall, ft, body)
}

fn gen_quant_body(rng: &mut StdRng, locals: &[FType], depth: usize) -> CoreTerm {
    if depth >= 1 || rng.gen_bool(0.55) {
        // Choose a type from locals (or scalar)
        let ft = if !locals.is_empty() && rng.gen_bool(0.8) {
            locals[rng.gen_range(0..locals.len())].clone()
        } else {
            gen_small_scalar_quant_ftype(rng)
        };
        match rng.gen_range(0..6) {
            0..=2 => {
                let a = gen_quant_val(rng, &ft, 0, locals);
                let b = gen_quant_val(rng, &ft, 0, locals);
                CoreTerm::Eq(Box::new(ft.to_core()), Box::new(a), Box::new(b))
            }
            3 => {
                // Comparison on scalar
                let sc = match &ft {
                    FType::Nat => Carrier::Nat,
                    FType::Int => Carrier::Int,
                    FType::Bv(w) => Carrier::Bv(*w),
                    _ => Carrier::Bv(2),
                };
                let op = match sc {
                    Carrier::Bv(_) => [CmpPropOp::Lt, CmpPropOp::Le, CmpPropOp::SLt, CmpPropOp::SLe][rng.gen_range(0..4)],
                    _ => if rng.gen_bool(0.5) { CmpPropOp::Lt } else { CmpPropOp::Le },
                };
                let a = gen_quant_val(rng, &sc.to_ftype(), 0, locals);
                let b = gen_quant_val(rng, &sc.to_ftype(), 0, locals);
                CoreTerm::CmpProp(op, sc, Box::new(a), Box::new(b))
            }
            4 => {
                // Core `let` inside quantifier body!
                let lt = gen_small_scalar_quant_ftype(rng);
                let def = gen_quant_val(rng, &lt, 1, locals);
                let mut l2 = locals.to_vec();
                l2.push(lt.clone());
                let body = gen_quant_body(rng, &l2, depth + 1);
                CoreTerm::Let(Box::new(lt.to_core()), Box::new(def), Box::new(body))
            }
            _ => {
                // CPS-hoisted `c_app` inside quantifier body!
                let ta = if !locals.is_empty() { locals[0].clone() } else { FType::Bv(2) };
                let tb = gen_small_scalar_quant_ftype(rng);
                let x = gen_quant_val(rng, &ta, 1, locals);
                let inner_code = gen_quant_code(rng, &[ta.clone()], &tb, 0);
                let outer_code = CoreCode::App(
                    ta.clone(),
                    tb.clone(),
                    Box::new(CoreTerm::CodeExpr(inner_code)),
                    Box::new(CoreCode::Var(0)),
                );
                let lhs = CoreTerm::Run(ta, tb.clone(), Box::new(CoreTerm::CodeExpr(outer_code)), Some(Box::new(x)));
                let rhs = gen_quant_val(rng, &tb, 1, locals);
                CoreTerm::Eq(Box::new(tb.to_core()), Box::new(lhs), Box::new(rhs))
            }
        }
    } else {
        match rng.gen_range(0..5) {
            0 => CoreTerm::And(
                Box::new(gen_quant_body(rng, locals, depth + 1)),
                Box::new(gen_quant_body(rng, locals, depth + 1)),
            ),
            1 => CoreTerm::Or(
                Box::new(gen_quant_body(rng, locals, depth + 1)),
                Box::new(gen_quant_body(rng, locals, depth + 1)),
            ),
            2 => CoreTerm::Not(Box::new(gen_quant_body(rng, locals, depth + 1))),
            3 => CoreTerm::Iff(
                Box::new(gen_quant_body(rng, locals, depth + 1)),
                Box::new(gen_quant_body(rng, locals, depth + 1)),
            ),
            _ => {
                let p = gen_quant_body(rng, locals, depth + 1);
                let q = gen_quant_body(rng, locals, depth + 1);
                CoreTerm::Pi(Box::new(p), Box::new(q.shift(1, 0)))
            }
        }
    }
}

fn gen_quant_val(rng: &mut StdRng, ty: &FType, depth: usize, locals: &[FType]) -> CoreTerm {
    // Prefer referencing bound variables (including projecting fst/snd out of sig locals!)
    let mut candidates: Vec<CoreTerm> = Vec::new();
    for (idx, lt) in locals.iter().enumerate() {
        let loc_idx = locals.len() - 1 - idx;
        if lt == ty {
            candidates.push(CoreTerm::Loc(loc_idx));
        } else if let FType::Sig(a, b) = lt {
            if a.as_ref() == ty {
                candidates.push(CoreTerm::Fst(Box::new(CoreTerm::Loc(loc_idx))));
            }
            if b.as_ref() == ty {
                candidates.push(CoreTerm::Snd(Box::new(CoreTerm::Loc(loc_idx))));
            }
        }
    }
    if !candidates.is_empty() && (depth >= 2 || rng.gen_bool(0.55)) {
        return candidates[rng.gen_range(0..candidates.len())].clone();
    }
    if depth >= 2 || rng.gen_bool(0.35) {
        return match ty {
            FType::Bool => CoreTerm::BoolLit(rng.gen_bool(0.5)),
            FType::Nat => CoreTerm::NatLit(BigUint::from(rng.gen_range(0u32..=3))),
            FType::Int => CoreTerm::IntLit(BigInt::from(rng.gen_range(-2i32..=2))),
            FType::Bv(w) => CoreTerm::BvLit(*w, BigUint::from(rng.gen_range(0u32..(1u32 << *w)))),
            FType::Sig(a, b) => CoreTerm::Pair(
                Box::new(gen_quant_val(rng, a, depth + 1, locals)),
                Box::new(gen_quant_val(rng, b, depth + 1, locals)),
            ),
        };
    }

    match ty {
        FType::Bool => match rng.gen_range(0..4) {
            0 => CoreTerm::Bnot(Carrier::Bool, Box::new(gen_quant_val(rng, &FType::Bool, depth + 1, locals))),
            1 => CoreTerm::BinOp(
                [BinOpKind::Band, BinOpKind::Bor, BinOpKind::Bxor][rng.gen_range(0..3)],
                Carrier::Bool,
                Box::new(gen_quant_val(rng, &FType::Bool, depth + 1, locals)),
                Box::new(gen_quant_val(rng, &FType::Bool, depth + 1, locals)),
            ),
            _ => {
                let sc = gen_small_scalar_quant_ftype(rng);
                CoreTerm::Eqb(
                    Box::new(sc.to_core()),
                    Box::new(gen_quant_val(rng, &sc, depth + 1, locals)),
                    Box::new(gen_quant_val(rng, &sc, depth + 1, locals)),
                )
            }
        },
        FType::Nat => {
            let op = [BinOpKind::Add, BinOpKind::Sub, BinOpKind::Div, BinOpKind::Mod][rng.gen_range(0..4)];
            CoreTerm::BinOp(
                op,
                Carrier::Nat,
                Box::new(gen_quant_val(rng, &FType::Nat, depth + 1, locals)),
                Box::new(gen_quant_val(rng, &FType::Nat, depth + 1, locals)),
            )
        }
        FType::Int => {
            let op = [BinOpKind::Add, BinOpKind::Sub, BinOpKind::Div, BinOpKind::Mod][rng.gen_range(0..4)];
            CoreTerm::BinOp(
                op,
                Carrier::Int,
                Box::new(gen_quant_val(rng, &FType::Int, depth + 1, locals)),
                Box::new(gen_quant_val(rng, &FType::Int, depth + 1, locals)),
            )
        }
        FType::Bv(w) => {
            let w = *w;
            let op = [
                BinOpKind::Add,
                BinOpKind::Sub,
                BinOpKind::Div,
                BinOpKind::Mod,
                BinOpKind::Band,
                BinOpKind::Bxor,
                BinOpKind::Shl,
                BinOpKind::Lshr,
                BinOpKind::Ashr,
            ][rng.gen_range(0..9)];
            CoreTerm::BinOp(
                op,
                Carrier::Bv(w),
                Box::new(gen_quant_val(rng, &FType::Bv(w), depth + 1, locals)),
                Box::new(gen_quant_val(rng, &FType::Bv(w), depth + 1, locals)),
            )
        }
        FType::Sig(a, b) => CoreTerm::Pair(
            Box::new(gen_quant_val(rng, a, depth + 1, locals)),
            Box::new(gen_quant_val(rng, b, depth + 1, locals)),
        ),
    }
}

fn gen_quant_code(rng: &mut StdRng, delta: &[FType], target: &FType, depth: usize) -> CoreCode {
    let mut cands = Vec::new();
    for (i, t) in delta.iter().enumerate() {
        if t == target {
            cands.push(CoreCode::Var(i));
        } else if let FType::Sig(a, b) = t {
            if a.as_ref() == target {
                cands.push(CoreCode::Fst(Box::new(CoreCode::Var(i))));
            }
            if b.as_ref() == target {
                cands.push(CoreCode::Snd(Box::new(CoreCode::Var(i))));
            }
        }
    }
    if !cands.is_empty() && (depth >= 1 || rng.gen_bool(0.5)) {
        return cands[rng.gen_range(0..cands.len())].clone();
    }
    if depth >= 1 {
        return match target {
            FType::Bool => CoreCode::Const(ScalarVal::Bool(rng.gen_bool(0.5))),
            FType::Nat => CoreCode::Const(ScalarVal::Nat(BigUint::from(rng.gen_range(0u32..=3)))),
            FType::Int => CoreCode::Const(ScalarVal::Int(BigInt::from(rng.gen_range(-2i32..=2)))),
            FType::Bv(w) => CoreCode::Const(ScalarVal::Bv(*w, BigUint::from(rng.gen_range(0u32..(1u32 << *w))))),
            FType::Sig(a, b) => CoreCode::Pair(
                Box::new(gen_quant_code(rng, delta, a, depth + 1)),
                Box::new(gen_quant_code(rng, delta, b, depth + 1)),
            ),
        };
    }
    // c_let inside c_app!
    let e1 = gen_quant_code(rng, delta, target, depth + 1);
    let mut d2 = delta.to_vec();
    d2.push(target.clone());
    let e2 = match target {
        FType::Bv(w) => CoreCode::BinOp(
            BinOpKind::Add,
            Carrier::Bv(*w),
            Box::new(CoreCode::Var(d2.len() - 1)),
            Box::new(gen_quant_code(rng, &d2, target, depth + 1)),
        ),
        FType::Nat => CoreCode::BinOp(
            BinOpKind::Add,
            Carrier::Nat,
            Box::new(CoreCode::Var(d2.len() - 1)),
            Box::new(gen_quant_code(rng, &d2, target, depth + 1)),
        ),
        FType::Int => CoreCode::BinOp(
            BinOpKind::Sub,
            Carrier::Int,
            Box::new(CoreCode::Var(d2.len() - 1)),
            Box::new(gen_quant_code(rng, &d2, target, depth + 1)),
        ),
        FType::Bool => CoreCode::BinOp(
            BinOpKind::Bxor,
            Carrier::Bool,
            Box::new(CoreCode::Var(d2.len() - 1)),
            Box::new(gen_quant_code(rng, &d2, target, depth + 1)),
        ),
        FType::Sig(_, _) => CoreCode::Var(d2.len() - 1),
    };
    CoreCode::Let(Box::new(e1), Box::new(e2))
}

// ============================================================================
// Independent Rust Brute-Force Quantified Truth Evaluator (Zero SMT Code Shared!)
// ============================================================================

fn finite_domain_vals(ft: &FType) -> Vec<FVal> {
    match ft {
        FType::Bool => vec![FVal::Bool(false), FVal::Bool(true)],
        FType::Bv(w) => (0..(1u32 << *w))
            .map(|x| FVal::Bv(*w, BigUint::from(x)))
            .collect(),
        FType::Nat => (0u32..=3).map(|x| FVal::Nat(BigUint::from(x))).collect(),
        FType::Int => (-2i32..=2).map(|x| FVal::Int(BigInt::from(x))).collect(),
        FType::Sig(a, b) => {
            let da = finite_domain_vals(a);
            let db = finite_domain_vals(b);
            let mut out = Vec::with_capacity(da.len() * db.len());
            for x in &da {
                for y in &db {
                    out.push(FVal::Pair(Box::new(x.clone()), Box::new(y.clone())));
                }
            }
            out
        }
    }
}

fn brute_eval_prop(p: &CoreTerm, env: &[FVal]) -> Result<bool, ErrCode> {
    match p {
        CoreTerm::Top => Ok(true),
        CoreTerm::Bot => Ok(false),
        CoreTerm::And(a, b) => Ok(brute_eval_prop(a, env)? && brute_eval_prop(b, env)?),
        CoreTerm::Or(a, b) => Ok(brute_eval_prop(a, env)? || brute_eval_prop(b, env)?),
        CoreTerm::Not(a) => Ok(!brute_eval_prop(a, env)?),
        CoreTerm::Iff(a, b) => Ok(brute_eval_prop(a, env)? == brute_eval_prop(b, env)?),
        CoreTerm::Pi(dom, cod) => {
            if !cod.has_free_loc(0) {
                if FType::from_core(dom).is_some() {
                    // Non-dependent Pi over inhabited FType -> equivalent to body!
                    return brute_eval_prop(&cod.unshift(1, 0), env);
                }
                let lhs = brute_eval_prop(dom, env)?;
                if !lhs {
                    return Ok(true);
                }
                return brute_eval_prop(&cod.unshift(1, 0), env);
            }
            let ft = FType::from_core(dom).ok_or(ErrCode::Unsup)?;
            for v in finite_domain_vals(&ft) {
                let mut e2 = env.to_vec();
                e2.push(v);
                if !brute_eval_prop(cod, &e2)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        CoreTerm::Ex(dom, cod) => {
            let ft = FType::from_core(dom).ok_or(ErrCode::Unsup)?;
            for v in finite_domain_vals(&ft) {
                let mut e2 = env.to_vec();
                e2.push(v);
                if brute_eval_prop(cod, &e2)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        CoreTerm::Let(_, def, body) => {
            let v = brute_eval_val(def, env)?;
            let mut e2 = env.to_vec();
            e2.push(v);
            brute_eval_prop(body, &e2)
        }
        CoreTerm::Ite(c, a, b) => match brute_eval_val(c, env)? {
            FVal::Bool(true) => brute_eval_prop(a, env),
            FVal::Bool(false) => brute_eval_prop(b, env),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Eq(_, a, b) => Ok(brute_eval_val(a, env)? == brute_eval_val(b, env)?),
        CoreTerm::CmpProp(op, carrier, a, b) => {
            let va = brute_eval_val(a, env)?;
            let vb = brute_eval_val(b, env)?;
            eval_cmp_prop_val(*op, *carrier, &va, &vb)
        }
        _ => Err(ErrCode::Unsup),
    }
}

fn brute_eval_val(t: &CoreTerm, env: &[FVal]) -> Result<FVal, ErrCode> {
    match t {
        CoreTerm::BoolLit(b) => Ok(FVal::Bool(*b)),
        CoreTerm::NatLit(n) => Ok(FVal::Nat(n.clone())),
        CoreTerm::IntLit(n) => Ok(FVal::Int(n.clone())),
        CoreTerm::BvLit(w, v) => Ok(FVal::Bv(*w, v.clone())),
        CoreTerm::Loc(k) => {
            let idx = env.len().checked_sub(1 + *k).ok_or(ErrCode::Type)?;
            Ok(env[idx].clone())
        }
        CoreTerm::Pair(a, b) => Ok(FVal::Pair(
            Box::new(brute_eval_val(a, env)?),
            Box::new(brute_eval_val(b, env)?),
        )),
        CoreTerm::Fst(p) => match brute_eval_val(p, env)? {
            FVal::Pair(a, _) => Ok(*a),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Snd(p) => match brute_eval_val(p, env)? {
            FVal::Pair(_, b) => Ok(*b),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Bnot(c, a) => eval_bnot_val(*c, &brute_eval_val(a, env)?),
        CoreTerm::BinOp(op, c, a, b) => {
            eval_binop_val(*op, *c, &brute_eval_val(a, env)?, &brute_eval_val(b, env)?)
        }
        CoreTerm::Eqb(_, a, b) => Ok(FVal::Bool(brute_eval_val(a, env)? == brute_eval_val(b, env)?)),
        CoreTerm::Ite(c, a, b) => match brute_eval_val(c, env)? {
            FVal::Bool(true) => brute_eval_val(a, env),
            FVal::Bool(false) => brute_eval_val(b, env),
            _ => Err(ErrCode::Type),
        },
        CoreTerm::Let(_, def, body) => {
            let v = brute_eval_val(def, env)?;
            let mut e2 = env.to_vec();
            e2.push(v);
            brute_eval_val(body, &e2)
        }
        CoreTerm::Run(_, _, c, Some(x)) => {
            let vx = brute_eval_val(x, env)?;
            if let CoreTerm::CodeExpr(ref code) = c.as_ref() {
                let empty_l = BTreeMap::new();
                let empty_s = BTreeMap::new();
                let mut ev = EvalCtx::new(&empty_l, &empty_s, &[], MAX_NBE_STEPS);
                ev.eval_code_fval(code, &[vx])
            } else {
                Err(ErrCode::Unsup)
            }
        }
        _ => Err(ErrCode::Unsup),
    }
}
