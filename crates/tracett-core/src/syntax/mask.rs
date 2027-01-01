//! Lightweight LL(2) + scope/arity 256-token logit mask for inference & RL rollouts
//! (Spec Section 7). Eliminates syntax/canonical/`E_TERM` waste before sampling.

use crate::ast::{MAX_BV_WIDTH, MAX_HEX_DIGITS};
use crate::backend::BackendKind;
use crate::machine::{HoleStatus, SearchMachine};
use crate::parser::token_to_code_op;
use crate::vocab::{Token, USED_VOCAB_SIZE, VOCAB_SIZE};

/// Compute a 256-entry boolean mask (`true` = allowed) for the next LLM token
/// given the current `SearchMachine` state and `prefix` tokens of the in-progress command.
pub fn compute_logit_mask(machine: &SearchMachine, prefix: &[Token]) -> [bool; VOCAB_SIZE] {
    let mut mask = compute_base_logit_mask(machine, prefix);
    if machine.terminated {
        return mask;
    }

    // Exact-BAN prefix-trie duplicate blocking (BACKLOG §11.4):
    // Block emitting an exact already-banned command (either directly at NEWLINE_ID or at
    // the last discriminating token whose only legal completion is a banned command), while
    // guaranteeing at least one legal token always remains.
    if machine.config.ban_blocking {
        let banned = machine.active_banned_commands();
        if !banned.is_empty() {
            apply_exact_ban_blocking(machine, prefix, &banned, &mut mask);
        }
    }
    mask
}

fn apply_exact_ban_blocking(
    machine: &SearchMachine,
    prefix: &[Token],
    banned: &[Vec<Token>],
    mask: &mut [bool; VOCAB_SIZE],
) {
    let orig = *mask;
    let mut changed = false;

    // 1. If `prefix` already equals a banned command, block terminating with NEWLINE.
    if mask[Token::Newline as usize] && banned.iter().any(|b| b.as_slice() == prefix) {
        mask[Token::Newline as usize] = false;
        changed = true;
    }

    // 2. For any legal non-newline token `t` where `prefix ++ [t]` is a prefix of at least one
    //    banned command, check if stepping `t` forces a dead-end along single-token completions
    //    (e.g. closing `)` / `NEWLINE` for `IND $0`, `INTRO`, or `(c_var N0)`).
    let mut next_buf: Vec<Token> = Vec::with_capacity(prefix.len() + 16);
    for tid in 0..USED_VOCAB_SIZE {
        if !mask[tid] || tid == Token::Newline as usize {
            continue;
        }
        let Some(tok) = Token::from_u8(tid as u8) else {
            continue;
        };
        let matches_any = banned
            .iter()
            .any(|b| b.len() > prefix.len() && b[..prefix.len()] == *prefix && b[prefix.len()] == tok);
        if !matches_any {
            continue;
        }
        next_buf.clear();
        next_buf.extend_from_slice(prefix);
        next_buf.push(tok);
        if is_forced_banned_dead_end(machine, &mut next_buf, banned) {
            mask[tid] = false;
            changed = true;
        }
    }

    // Safety fallback: never zero out the logit mask completely.
    if changed && !mask.iter().any(|&v| v) {
        *mask = orig;
    }
}

fn is_forced_banned_dead_end(
    machine: &SearchMachine,
    cur: &mut Vec<Token>,
    banned: &[Vec<Token>],
) -> bool {
    // Follow forced single-token continuations (e.g., closing `)` tokens) up to 16 steps.
    for _ in 0..16 {
        let mut m = compute_base_logit_mask(machine, cur);
        if m[Token::Newline as usize] && banned.iter().any(|b| b.as_slice() == cur.as_slice()) {
            m[Token::Newline as usize] = false;
        }
        let mut legal_count = 0usize;
        let mut sole_tok: Option<Token> = None;
        for tid in 0..USED_VOCAB_SIZE {
            if m[tid] {
                legal_count += 1;
                if legal_count > 1 {
                    return false;
                }
                sole_tok = Token::from_u8(tid as u8);
            }
        }
        if legal_count == 0 {
            return true;
        }
        let Some(next_tok) = sole_tok else {
            return false;
        };
        if next_tok == Token::Newline {
            return false;
        }
        let still_prefix = banned.iter().any(|b| {
            b.len() > cur.len() && b[..cur.len()] == cur[..] && b[cur.len()] == next_tok
        });
        if !still_prefix {
            return false;
        }
        cur.push(next_tok);
    }
    false
}

fn has_valid_focus_targets(machine: &SearchMachine) -> bool {
    let Some(cur_id) = machine.state.focus else {
        return false;
    };
    let cur = &machine.state.holes[&cur_id];
    if cur.touched || cur.parent_cut_slot.is_some() {
        return false;
    }
    let Some(pid) = cur.parent else {
        return false;
    };
    if let HoleStatus::Refined { children, .. } = &machine.state.holes[&pid].status {
        for &c in children {
            if c != cur_id && matches!(machine.state.holes[&c].status, HoleStatus::Open) {
                return true;
            }
        }
    }
    false
}

fn compute_base_logit_mask(machine: &SearchMachine, prefix: &[Token]) -> [bool; VOCAB_SIZE] {
    let mut mask = [false; VOCAB_SIZE];
    if machine.terminated {
        return mask;
    }

    // 1. Inside an open `< ... >` hex literal?
    if let Some(angle_idx) = find_unclosed_angle(prefix) {
        let prev_before_angle = angle_idx.checked_sub(1).and_then(|i| prefix.get(i).copied());
        let inside = &prefix[angle_idx + 1..];
        let is_signed = prev_before_angle == Some(Token::IntLit);
        let is_loc_ge8 = prev_before_angle == Some(Token::LocPlus);
        let max_hex_digits = angle_max_hex_digits(prefix, angle_idx);
        mask_inside_angle(inside, is_signed, is_loc_ge8, max_hex_digits, &mut mask);
        return mask;
    }

    // 2. Immediately after an escape prefix (`@+`, `$+`, `^+`, `?+`, `L+`) -> MUST emit `<`
    if let Some(&last) = prefix.last() {
        if matches!(
            last,
            Token::SlotPlus | Token::CtxPlus | Token::LocPlus | Token::HolePlus | Token::LemPlus
        ) {
            mask[Token::LAngle as usize] = true;
            return mask;
        }
    }

    // 3. Position 0: command opcode
    if prefix.is_empty() {
        if !machine.state.goal_started {
            mask[Token::Goal as usize] = true;
            mask[Token::Learn as usize] = true;
            mask[Token::Call as usize] = true;
        } else if machine.state.focus.is_none() {
            mask[Token::Qed as usize] = true;
            if machine.has_rollback_targets() {
                mask[Token::Back as usize] = true;
            }
            mask[Token::Learn as usize] = true;
            mask[Token::Call as usize] = true;
        } else {
            for op in [
                Token::Intro,
                Token::Try,
                Token::Call,
                Token::Learn,
            ] {
                mask[op as usize] = true;
            }
            if has_valid_focus_targets(machine) {
                mask[Token::Focus as usize] = true;
            }
            if machine.has_rollback_targets() {
                mask[Token::Back as usize] = true;
            }
            if machine.backend_kind == BackendKind::Lean {
                if machine.active_ctx_len() > 0 {
                    mask[Token::Ind as usize] = true;
                }
                mask[Token::Rw as usize] = true;
                if !machine.defined_lemmas().is_empty() || !machine.live_slots().is_empty() {
                    mask[Token::Unfold as usize] = true;
                }
            } else {
                mask[Token::Step as usize] = true;
                mask[Token::Eval as usize] = true;
            }
        }
        return mask;
    }

    // 4. Command-head & term-level LL(2) + scope/arity masking
    let op = prefix[0];
    let rest = &prefix[1..];
    match op {
        Token::Qed | Token::Intro => {
            if rest.is_empty() {
                mask[Token::Newline as usize] = true;
            }
        }
        Token::Ind if machine.backend_kind == BackendKind::Lean => {
            // IND $j
            if rest.is_empty() {
                let d = machine.active_ctx_len();
                for j in 0..d.min(16) {
                    mask[Token::Ctx0 as usize + j] = true;
                }
                if d > 16 {
                    mask[Token::CtxPlus as usize] = true;
                }
            } else if is_complete_addr(rest) {
                mask[Token::Newline as usize] = true;
            }
        }
        Token::Rw if machine.backend_kind == BackendKind::Lean => {
            // RW Term [ PosLit ]
            if is_complete_term(rest) {
                mask[Token::Newline as usize] = true;
                for n in 1..=15 {
                    mask[Token::N0 as usize + n] = true;
                }
                mask[Token::LAngle as usize] = true;
            } else if let Some(after_t) = skip_complete_term(rest) {
                if is_complete_pos_lit(after_t) {
                    mask[Token::Newline as usize] = true;
                }
            } else {
                mask_term_position(machine, rest, TermCtx::OpenNoHoles, false, &mut mask);
            }
        }
        Token::Unfold if machine.backend_kind == BackendKind::Lean => {
            // UNFOLD (Lk | @k) [ $j ]
            if rest.is_empty() {
                for lem in machine.defined_lemmas() {
                    if lem < 16 {
                        mask[Token::Lem0 as usize + lem] = true;
                    } else {
                        mask[Token::LemPlus as usize] = true;
                    }
                }
                for s in machine.live_slots() {
                    if s < 16 {
                        mask[Token::Slot0 as usize + s] = true;
                    } else {
                        mask[Token::SlotPlus as usize] = true;
                    }
                }
            } else if let Some(after_target) = skip_complete_addr(rest) {
                if after_target.is_empty() {
                    mask[Token::Newline as usize] = true;
                    let d = machine.active_ctx_len();
                    for j in 0..d.min(16) {
                        mask[Token::Ctx0 as usize + j] = true;
                    }
                    if d > 16 {
                        mask[Token::CtxPlus as usize] = true;
                    }
                } else if is_complete_addr(after_target) {
                    mask[Token::Newline as usize] = true;
                }
            }
        }
        Token::Goal => {
            // GOAL ?0 : Term
            match rest.len() {
                0 => { mask[Token::Hole0 as usize] = true; }
                1 => { mask[Token::Colon as usize] = true; }
                _ => {
                    let term_slice = &rest[2..];
                    mask_term_position(machine, term_slice, TermCtx::ClosedNoHoles, true, &mut mask);
                }
            }
        }
        Token::Focus => {
            if rest.is_empty() {
                // Only valid untouched siblings
                if let Some(cur_id) = machine.state.focus {
                    let cur = &machine.state.holes[&cur_id];
                    if !cur.touched && cur.parent_cut_slot.is_none() {
                        if let Some(pid) = cur.parent {
                            if let HoleStatus::Refined { children, .. } = &machine.state.holes[&pid].status {
                                for &c in children {
                                    if c != cur_id && matches!(machine.state.holes[&c].status, HoleStatus::Open) {
                                        allow_hole_id(c, &mut mask);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if is_complete_addr(rest) {
                mask[Token::Newline as usize] = true;
            }
        }
        Token::Back => {
            if rest.is_empty() {
                let (holes, slots) = machine.rollback_targets();
                for h in holes {
                    allow_hole_id(h, &mut mask);
                }
                for s in slots {
                    allow_slot_id(s, &mut mask);
                }
            } else if is_complete_addr(rest) {
                mask[Token::Newline as usize] = true;
            }
        }
        Token::Try => {
            // TRY ?cur := Term
            if rest.is_empty() {
                if let Some(cur) = machine.state.focus {
                    allow_hole_id(cur, &mut mask);
                }
            } else if let Some(after_h) = skip_complete_addr(rest) {
                if after_h.is_empty() {
                    mask[Token::Assign as usize] = true;
                } else {
                    let term_slice = &after_h[1..];
                    mask_term_position(machine, term_slice, TermCtx::TryRhs, true, &mut mask);
                }
            }
        }
        Token::Step if machine.backend_kind != BackendKind::Lean => {
            // STEP @fresh : Type := Term
            if rest.is_empty() {
                let live = machine.live_slots();
                for id in 0..16 {
                    if !live.contains(&id) {
                        mask[Token::Slot0 as usize + id] = true;
                    }
                }
                mask[Token::SlotPlus as usize] = true;
            } else if let Some(after_s) = skip_complete_addr(rest) {
                if after_s.is_empty() {
                    mask[Token::Colon as usize] = true;
                } else {
                    let after_colon = &after_s[1..];
                    if let Some(assign_idx) = find_top_level_token(after_colon, Token::Assign) {
                        let rhs_slice = &after_colon[assign_idx + 1..];
                        mask_term_position(machine, rhs_slice, TermCtx::StepRhs, true, &mut mask);
                    } else {
                        mask_term_position(machine, after_colon, TermCtx::OpenNoHoles, false, &mut mask);
                        if is_complete_term(after_colon) {
                            mask[Token::Assign as usize] = true;
                        }
                    }
                }
            }
        }
        Token::Learn => {
            // LEARN Lfresh : Type := Term
            if rest.is_empty() {
                let defs = machine.defined_lemmas();
                for id in 0..16 {
                    if !defs.contains(&id) {
                        mask[Token::Lem0 as usize + id] = true;
                    }
                }
                mask[Token::LemPlus as usize] = true;
            } else if let Some(after_l) = skip_complete_addr(rest) {
                if after_l.is_empty() {
                    mask[Token::Colon as usize] = true;
                } else {
                    let after_colon = &after_l[1..];
                    if let Some(assign_idx) = find_top_level_token(after_colon, Token::Assign) {
                        let rhs_slice = &after_colon[assign_idx + 1..];
                        mask_term_position(machine, rhs_slice, TermCtx::ClosedNoHoles, true, &mut mask);
                    } else {
                        mask_term_position(machine, after_colon, TermCtx::ClosedNoHoles, false, &mut mask);
                        if is_complete_term(after_colon) {
                            mask[Token::Assign as usize] = true;
                        }
                    }
                }
            }
        }
        Token::Eval if machine.backend_kind != BackendKind::Lean => {
            // EVAL Term [ PosLit ]
            if is_complete_term(rest) {
                mask[Token::Newline as usize] = true;
                for n in 1..=15 {
                    mask[Token::N0 as usize + n] = true;
                }
                mask[Token::LAngle as usize] = true;
            } else if let Some(after_t) = skip_complete_term(rest) {
                if is_complete_pos_lit(after_t) {
                    mask[Token::Newline as usize] = true;
                }
            } else {
                mask_term_position(machine, rest, TermCtx::OpenNoHoles, false, &mut mask);
            }
        }
        Token::Call => {
            // CALL (?cur := O_SMT) | (@k/Lk := O_SMT Term) | (_ := (O_FUZZ | O_SMT) Term)
            if rest.is_empty() {
                if !machine.state.goal_started {
                    let defs = machine.defined_lemmas();
                    for id in 0..16 {
                        if !defs.contains(&id) {
                            mask[Token::Lem0 as usize + id] = true;
                        }
                    }
                    mask[Token::LemPlus as usize] = true;
                } else {
                    if let Some(cur) = machine.state.focus {
                        allow_hole_id(cur, &mut mask);
                    }
                    mask[Token::Underscore as usize] = true;
                    if machine.backend_kind != BackendKind::Lean {
                        let live = machine.live_slots();
                        for id in 0..16 {
                            if !live.contains(&id) {
                                mask[Token::Slot0 as usize + id] = true;
                            }
                        }
                        mask[Token::SlotPlus as usize] = true;
                    }
                    let defs = machine.defined_lemmas();
                    for id in 0..16 {
                        if !defs.contains(&id) {
                            mask[Token::Lem0 as usize + id] = true;
                        }
                    }
                    mask[Token::LemPlus as usize] = true;
                }
            } else if rest[0] == Token::Underscore {
                match rest.len() {
                    1 => { mask[Token::Assign as usize] = true; }
                    2 => {
                        mask[Token::OFuzz as usize] = true;
                        mask[Token::OSmt as usize] = true;
                    }
                    _ => {
                        let arg_slice = &rest[3..];
                        if rest[2] == Token::OFuzz && arg_slice.is_empty() {
                            if let Some(cur) = machine.state.focus {
                                allow_hole_id(cur, &mut mask);
                            }
                            mask_term_position(machine, arg_slice, TermCtx::OpenNoHoles, true, &mut mask);
                        } else if rest[2] == Token::OFuzz && is_complete_addr(arg_slice) {
                            mask[Token::Newline as usize] = true;
                        } else {
                            mask_term_position(machine, arg_slice, TermCtx::OpenNoHoles, true, &mut mask);
                        }
                    }
                }
            } else if let Some(after_target) = skip_complete_addr(rest) {
                let is_hole = rest[0].small_hole().is_some() || rest[0] == Token::HolePlus;
                let is_lem = rest[0].small_lemma().is_some() || rest[0] == Token::LemPlus;
                if after_target.is_empty() {
                    mask[Token::Assign as usize] = true;
                } else if after_target.len() == 1 {
                    mask[Token::OSmt as usize] = true;
                } else if is_hole {
                    if after_target.len() == 2 {
                        mask[Token::Newline as usize] = true;
                    }
                } else {
                    let arg_slice = &after_target[2..];
                    let ctx = if is_lem { TermCtx::ClosedNoHoles } else { TermCtx::OpenNoHoles };
                    mask_term_position(machine, arg_slice, ctx, true, &mut mask);
                }
            }
        }
        _ => {}
    }

    mask
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TermCtx {
    ClosedNoHoles,
    OpenNoHoles,
    TryRhs,
    StepRhs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameKind {
    Empty,
    Type { done: bool },
    BvWidthOnly { done: bool },
    BvLit { count: u8 },
    ZextSext { count: u8 },
    Extract { count: u8 },
    IntLit { done: bool },
    Binder { expected: usize, bind_after: usize, count: usize },
    FixedArgs { expected: usize, count: usize },
    CodeCVar { done: bool },
    CodeCConst { done: bool },
    CodeCLet { count: usize },
    CodeCOpHead,
    CodeCOpZextSext { count: u8 },
    CodeCOpExtract { count: u8 },
    CodeCOpArgs { expected: usize, count: usize },
    CodeCApp { count: usize },
    App { count: usize },
}

fn mask_term_position(
    machine: &SearchMachine,
    slice: &[Token],
    ctx: TermCtx,
    allow_nl_on_complete: bool,
    mask: &mut [bool; VOCAB_SIZE],
) {
    if !slice.is_empty() && is_complete_term(slice) {
        if allow_nl_on_complete {
            mask[Token::Newline as usize] = true;
        }
        return;
    }

    // Replay parenthesized stack on `slice` to compute local_depth, code_let_depth, and active frame
    let mut stack: Vec<FrameKind> = Vec::new();
    let mut local_depth: usize = 0;
    let mut code_let_depth: usize = 0;
    let mut i = 0;
    let mut holes_used_in_slice = 0usize;

    while i < slice.len() {
        let t = slice[i];
        if t == Token::LParen {
            stack.push(FrameKind::Empty);
            i += 1;
            continue;
        }
        if t == Token::RParen {
            if let Some(popped) = stack.pop() {
                if let FrameKind::Binder { bind_after, count, .. } = popped {
                    if count >= bind_after && local_depth > 0 {
                        local_depth -= 1;
                    }
                }
                if let FrameKind::CodeCLet { count } = popped {
                    if count >= 1 && code_let_depth > 0 {
                        code_let_depth -= 1;
                    }
                }
                advance_parent_frame(&mut stack, &mut local_depth, &mut code_let_depth);
            }
            i += 1;
            continue;
        }
        if t == Token::LAngle {
            // Skip balanced `<...>`
            while i < slice.len() && slice[i] != Token::RAngle {
                i += 1;
            }
            if i < slice.len() {
                i += 1;
            }
            advance_parent_frame(&mut stack, &mut local_depth, &mut code_let_depth);
            continue;
        }
        // Check escape prefix
        if matches!(t, Token::SlotPlus | Token::CtxPlus | Token::LocPlus | Token::HolePlus | Token::LemPlus) {
            if t == Token::HolePlus {
                holes_used_in_slice += 1;
            }
            i += 1;
            if i < slice.len() && slice[i] == Token::LAngle {
                while i < slice.len() && slice[i] != Token::RAngle {
                    i += 1;
                }
                if i < slice.len() {
                    i += 1;
                }
            }
            advance_parent_frame(&mut stack, &mut local_depth, &mut code_let_depth);
            continue;
        }
        if t.small_hole().is_some() {
            holes_used_in_slice += 1;
        }

        // First token right after `(`
        if let Some(FrameKind::Empty) = stack.last() {
            let new_frame = match t {
                Token::Type => FrameKind::Type { done: false },
                Token::BV => FrameKind::BvWidthOnly { done: false },
                Token::Bv => FrameKind::BvLit { count: 0 },
                Token::Zext | Token::Sext => FrameKind::ZextSext { count: 0 },
                Token::Extract => FrameKind::Extract { count: 0 },
                Token::IntLit => FrameKind::IntLit { done: false },
                Token::Lam | Token::Pi | Token::Sig | Token::Ex => {
                    FrameKind::Binder { expected: 2, bind_after: 1, count: 0 }
                }
                Token::Let => FrameKind::Binder { expected: 3, bind_after: 2, count: 0 },
                Token::Fst | Token::Snd | Token::Inl | Token::Inr | Token::Dne
                | Token::Not | Token::Bnot | Token::Cost | Token::Sym | Token::Succ
                | Token::Ipos | Token::Ineg | Token::List | Token::Nil | Token::Len
                | Token::StepRel => FrameKind::FixedArgs { expected: 1, count: 0 },
                Token::Arrow | Token::Pair | Token::Absurd | Token::And | Token::Or
                | Token::Iff | Token::Code | Token::Lt | Token::Le | Token::SLt | Token::SLe
                | Token::Eqb | Token::Concat | Token::Cong | Token::Trans | Token::Cons
                | Token::Map | Token::Zip => {
                    FrameKind::FixedArgs { expected: 2, count: 0 }
                }
                Token::Ite | Token::Eq | Token::Subst | Token::Get | Token::Set
                | Token::Fold | Token::Slice => {
                    FrameKind::FixedArgs { expected: 3, count: 0 }
                }
                Token::Eqv | Token::Reach | Token::Inv => FrameKind::FixedArgs { expected: 4, count: 0 },
                Token::CVar => FrameKind::CodeCVar { done: false },
                Token::CConst => FrameKind::CodeCConst { done: false },
                Token::CLet => FrameKind::CodeCLet { count: 0 },
                Token::COp => FrameKind::CodeCOpHead,
                Token::CApp => FrameKind::CodeCApp { count: 0 },
                _ => FrameKind::App { count: 1 },
            };
            *stack.last_mut().unwrap() = new_frame;
            i += 1;
            continue;
        }
        if let Some(FrameKind::CodeCOpHead) = stack.last() {
            let new_frame = match t {
                Token::Zext | Token::Sext => FrameKind::CodeCOpZextSext { count: 0 },
                Token::Extract => FrameKind::CodeCOpExtract { count: 0 },
                _ => {
                    let ar = token_to_code_op(t).map_or(2, |op| op.arity());
                    FrameKind::CodeCOpArgs { expected: ar, count: 0 }
                }
            };
            *stack.last_mut().unwrap() = new_frame;
            i += 1;
            continue;
        }
        advance_parent_frame(&mut stack, &mut local_depth, &mut code_let_depth);
        i += 1;
    }

    // Decide allowed tokens based on top of stack
    match stack.last().copied() {
        None => {
            allow_general_term_start(machine, ctx, local_depth, holes_used_in_slice, slice.is_empty(), mask);
        }
        Some(FrameKind::Empty) => {
            // Head after `(`: special forms, operator heads, CodeExpr heads (Track A only), or term start
            let allow_bv_ops = machine.backend_kind != BackendKind::Lean || machine.has_bv_in_zone1();
            for tok in [
                Token::Type, Token::IntLit, Token::Lam, Token::Pi, Token::Arrow, Token::Let,
                Token::Sig, Token::Ex, Token::Pair, Token::Fst, Token::Snd, Token::Inl,
                Token::Inr, Token::Ite, Token::Eq, Token::Subst, Token::Absurd, Token::Dne,
                Token::Succ, Token::Ipos, Token::Ineg,
                Token::And, Token::Or, Token::Not, Token::Iff, Token::Cong, Token::Sym, Token::Trans, Token::Eqb,
                Token::Add, Token::Sub, Token::Mul, Token::Div, Token::Mod,
                Token::Lt, Token::Le, Token::Ltb, Token::Leb,
                Token::Band, Token::Bor, Token::Bxor, Token::Bnot, Token::Concat, Token::Eqv,
            ] {
                mask[tok as usize] = true;
            }
            if allow_bv_ops {
                for tok in [
                    Token::BV, Token::Bv, Token::Zext, Token::Sext, Token::Extract,
                    Token::SLt, Token::SLe, Token::SLtb, Token::SLeb,
                    Token::Shl, Token::Lshr, Token::Ashr,
                ] {
                    mask[tok as usize] = true;
                }
            }
            if machine.backend_kind == BackendKind::Lean {
                for tok in [
                    Token::Nil, Token::Elim,
                    Token::List, Token::Cons, Token::Len, Token::Get, Token::Set,
                    Token::Map, Token::Fold, Token::Zip, Token::Slice,
                    Token::StepRel, Token::Reach, Token::Inv,
                ] {
                    mask[tok as usize] = true;
                }
            } else {
                for tok in [
                    Token::Code, Token::Run, Token::Cost,
                    Token::CVar, Token::CConst, Token::CLet, Token::COp, Token::CApp,
                ] {
                    mask[tok as usize] = true;
                }
            }
            allow_general_term_start(machine, ctx, local_depth, holes_used_in_slice, false, mask);
            // Underscore/Decide/Refl cannot be function head
            mask[Token::Underscore as usize] = false;
            mask[Token::Refl as usize] = false;
            mask[Token::Decide as usize] = false;
        }
        Some(FrameKind::Type { done }) => {
            if done {
                mask[Token::RParen as usize] = true;
            } else {
                for u in 0..15 {
                    mask[Token::N0 as usize + u] = true;
                }
            }
        }
        Some(FrameKind::BvWidthOnly { done }) => {
            if done {
                mask[Token::RParen as usize] = true;
            } else {
                allow_nonstd_bv_width_start(mask);
            }
        }
        Some(FrameKind::BvLit { count }) => match count {
            0 => allow_bv_width_start(mask),
            1 => allow_nat_lit_start(mask),
            _ => { mask[Token::RParen as usize] = true; }
        },
        Some(FrameKind::ZextSext { count }) => match count {
            0 => allow_bv_width_start(mask),
            1 => allow_general_term_start(machine, ctx, local_depth, holes_used_in_slice, false, mask),
            _ => { mask[Token::RParen as usize] = true; }
        },
        Some(FrameKind::Extract { count }) => match count {
            0 | 1 => allow_nat_lit_start(mask),
            2 => allow_general_term_start(machine, ctx, local_depth, holes_used_in_slice, false, mask),
            _ => { mask[Token::RParen as usize] = true; }
        },
        Some(FrameKind::IntLit { done }) => {
            if done {
                mask[Token::RParen as usize] = true;
            } else {
                allow_nat_lit_start(mask);
            }
        }
        Some(FrameKind::CodeCVar { done }) => {
            if done {
                mask[Token::RParen as usize] = true;
            } else {
                for k in 0..=code_let_depth.min(15) {
                    mask[Token::N0 as usize + k] = true;
                }
                if code_let_depth >= 16 {
                    mask[Token::LAngle as usize] = true;
                }
            }
        }
        Some(FrameKind::CodeCConst { done }) => {
            if done {
                mask[Token::RParen as usize] = true;
            } else {
                mask[Token::True as usize] = true;
                mask[Token::False as usize] = true;
                mask[Token::LParen as usize] = true;
                allow_nat_lit_start(mask);
            }
        }
        Some(FrameKind::CodeCOpHead) => {
            for tok in [
                Token::Zext, Token::Sext, Token::Extract,
                Token::Add, Token::Sub, Token::Mul, Token::Div, Token::Mod,
                Token::Ltb, Token::Leb, Token::SLtb, Token::SLeb, Token::Eqb,
                Token::Band, Token::Bor, Token::Bxor, Token::Bnot,
                Token::Shl, Token::Lshr, Token::Ashr, Token::Concat,
                Token::Ite, Token::Pair, Token::Fst, Token::Snd,
            ] {
                mask[tok as usize] = true;
            }
        }
        Some(FrameKind::CodeCOpArgs { expected, count }) => {
            if count >= expected {
                mask[Token::RParen as usize] = true;
            } else {
                mask[Token::LParen as usize] = true;
            }
        }
        Some(FrameKind::CodeCLet { count }) => {
            if count >= 2 {
                mask[Token::RParen as usize] = true;
            } else {
                mask[Token::LParen as usize] = true;
            }
        }
        Some(FrameKind::CodeCOpZextSext { count }) => match count {
            0 => allow_bv_width_start(mask),
            1 => { mask[Token::LParen as usize] = true; }
            _ => { mask[Token::RParen as usize] = true; }
        },
        Some(FrameKind::CodeCOpExtract { count }) => match count {
            0 | 1 => allow_nat_lit_start(mask),
            2 => { mask[Token::LParen as usize] = true; }
            _ => { mask[Token::RParen as usize] = true; }
        },
        Some(FrameKind::CodeCApp { count }) => {
            if count == 0 {
                allow_general_term_start(machine, ctx, local_depth, holes_used_in_slice, false, mask);
            } else if count == 1 {
                mask[Token::LParen as usize] = true;
            } else {
                mask[Token::RParen as usize] = true;
            }
        }
        Some(FrameKind::Binder { expected, count, .. })
        | Some(FrameKind::FixedArgs { expected, count }) => {
            if count >= expected {
                mask[Token::RParen as usize] = true;
            } else {
                allow_general_term_start(machine, ctx, local_depth, holes_used_in_slice, false, mask);
            }
        }
        Some(FrameKind::App { count }) => {
            allow_general_term_start(machine, ctx, local_depth, holes_used_in_slice, false, mask);
            if count >= 2 {
                mask[Token::RParen as usize] = true;
            }
        }
    }
}

fn advance_parent_frame(stack: &mut [FrameKind], local_depth: &mut usize, code_let_depth: &mut usize) {
    if let Some(top) = stack.last_mut() {
        match top {
            FrameKind::Empty => {
                *top = FrameKind::App { count: 1 };
            }
            FrameKind::Type { done }
            | FrameKind::BvWidthOnly { done }
            | FrameKind::IntLit { done }
            | FrameKind::CodeCVar { done }
            | FrameKind::CodeCConst { done } => {
                *done = true;
            }
            FrameKind::BvLit { count }
            | FrameKind::ZextSext { count }
            | FrameKind::CodeCOpZextSext { count }
            | FrameKind::Extract { count }
            | FrameKind::CodeCOpExtract { count } => {
                *count = count.saturating_add(1);
            }
            FrameKind::Binder { bind_after, count, .. } => {
                *count += 1;
                if *count == *bind_after {
                    *local_depth += 1;
                }
            }
            FrameKind::CodeCLet { count } => {
                *count += 1;
                if *count == 1 {
                    *code_let_depth += 1;
                }
            }
            FrameKind::FixedArgs { count, .. }
            | FrameKind::CodeCOpArgs { count, .. }
            | FrameKind::CodeCApp { count }
            | FrameKind::App { count } => {
                *count += 1;
            }
            _ => {}
        }
    }
}

fn allow_general_term_start(
    machine: &SearchMachine,
    ctx: TermCtx,
    local_depth: usize,
    holes_used: usize,
    at_rhs_root: bool,
    mask: &mut [bool; VOCAB_SIZE],
) {
    mask[Token::LParen as usize] = true;
    mask[Token::Underscore as usize] = true;
    // Standalone ground type/value atoms only (multi-arg/unary operators are head-only after `(`).
    for tok in [
        Token::Prop, Token::Bot, Token::Top, Token::Unit, Token::Bool, Token::True, Token::False,
        Token::Refl, Token::Decide, Token::Nat, Token::Int,
    ] {
        mask[tok as usize] = true;
    }
    if machine.backend_kind != BackendKind::Lean || machine.has_bv_in_zone1() {
        for tok in [Token::BV8, Token::BV16, Token::BV32, Token::BV64] {
            mask[tok as usize] = true;
        }
    }
    allow_nat_lit_start(mask);

    // Local binders `^k` strictly within `local_depth`
    for k in 0..local_depth.min(8) {
        mask[Token::Loc0 as usize + k] = true;
    }
    if local_depth > 8 {
        mask[Token::LocPlus as usize] = true;
    }

    // Defined lemmas `Lk`
    for lem in machine.defined_lemmas() {
        if lem < 16 {
            mask[Token::Lem0 as usize + lem] = true;
        } else {
            mask[Token::LemPlus as usize] = true;
        }
    }

    // Context `$j` and live `@k` (forbidden in closed LEARN/GOAL/CALL Lk)
    if ctx != TermCtx::ClosedNoHoles {
        let d = machine.active_ctx_len();
        for j in 0..d.min(16) {
            mask[Token::Ctx0 as usize + j] = true;
        }
        if d > 16 {
            mask[Token::CtxPlus as usize] = true;
        }
        for s in machine.live_slots() {
            if s < 16 {
                mask[Token::Slot0 as usize + s] = true;
            } else {
                mask[Token::SlotPlus as usize] = true;
            }
        }
    }

    // Holes `?h`: strictly monotonic fresh hole in TRY (never at root) or STEP (only at root)
    match ctx {
        TermCtx::TryRhs if !at_rhs_root => {
            allow_hole_id(machine.state.next_hole + holes_used, mask);
        }
        TermCtx::StepRhs if at_rhs_root => {
            allow_hole_id(machine.state.next_hole, mask);
        }
        _ => {}
    }
}

fn allow_hole_id(h: usize, mask: &mut [bool; VOCAB_SIZE]) {
    if h < 16 {
        mask[Token::Hole0 as usize + h] = true;
    } else {
        mask[Token::HolePlus as usize] = true;
    }
}

fn allow_slot_id(s: usize, mask: &mut [bool; VOCAB_SIZE]) {
    if s < 16 {
        mask[Token::Slot0 as usize + s] = true;
    } else {
        mask[Token::SlotPlus as usize] = true;
    }
}

fn allow_nat_lit_start(mask: &mut [bool; VOCAB_SIZE]) {
    for n in 0..=15 {
        mask[Token::N0 as usize + n] = true;
    }
    mask[Token::LAngle as usize] = true;
}

fn allow_bv_width_start(mask: &mut [bool; VOCAB_SIZE]) {
    mask[Token::BV8 as usize] = true;
    mask[Token::BV16 as usize] = true;
    mask[Token::BV32 as usize] = true;
    mask[Token::BV64 as usize] = true;
    allow_nonstd_bv_width_start(mask);
}

fn allow_nonstd_bv_width_start(mask: &mut [bool; VOCAB_SIZE]) {
    for n in 1..=15 {
        if n != 8 {
            mask[Token::N0 as usize + n] = true;
        }
    }
    mask[Token::LAngle as usize] = true;
}

fn find_unclosed_angle(tokens: &[Token]) -> Option<usize> {
    let mut open: Option<usize> = None;
    for (i, &t) in tokens.iter().enumerate() {
        if t == Token::LAngle {
            open = Some(i);
        } else if t == Token::RAngle {
            open = None;
        }
    }
    open
}

/// Determine the maximum legal hex digit count for an open `< ... >` at `prefix[angle_idx]`.
/// Inside `(bv W <...>)`, caps strictly to `ceil(width / 4)` (`BV8 <= 2`, `BV16 <= 4`,
/// `BV32 <= 8`, `BV64 <= 16`, or `ceil(w / 4)` for non-standard widths).
/// Inside `(BV <...>)` or the width position of `(bv <...> ...)`, caps to `4` (`MAX_BV_WIDTH = 0x1000`).
fn angle_max_hex_digits(prefix: &[Token], angle_idx: usize) -> usize {
    if angle_idx >= 1 {
        match prefix[angle_idx - 1] {
            Token::BV | Token::Bv => return 4,
            _ => {}
        }
    }
    if angle_idx >= 2 && prefix[angle_idx - 2] == Token::Bv {
        let width_opt: Option<usize> = match prefix[angle_idx - 1] {
            Token::BV8 => Some(8),
            Token::BV16 => Some(16),
            Token::BV32 => Some(32),
            Token::BV64 => Some(64),
            t => t.small_nat().map(|w| w as usize).filter(|&w| w >= 1),
        };
        if let Some(w) = width_opt {
            return ((w + 3) / 4).clamp(2, MAX_HEX_DIGITS);
        }
    }
    if angle_idx >= 4 && prefix[angle_idx - 1] == Token::RAngle {
        if let Some(open_rel) = prefix[..angle_idx - 1].iter().rposition(|&t| t == Token::LAngle) {
            if open_rel >= 1 && prefix[open_rel - 1] == Token::Bv {
                let mut w: usize = 0;
                let mut valid = true;
                for &d in &prefix[open_rel + 1..angle_idx - 1] {
                    if let Some(v) = d.hex_digit() {
                        w = w.saturating_mul(16).saturating_add(v as usize);
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid && w >= 1 {
                    let capped_w = w.min(MAX_BV_WIDTH as usize);
                    return ((capped_w + 3) / 4).clamp(2, MAX_HEX_DIGITS);
                }
            }
        }
    }
    MAX_HEX_DIGITS
}

fn mask_inside_angle(
    inside: &[Token],
    is_signed: bool,
    is_loc_ge8: bool,
    max_hex_digits: usize,
    mask: &mut [bool; VOCAB_SIZE],
) {
    let has_minus = inside.first() == Some(&Token::Minus);
    let digits = if has_minus { &inside[1..] } else { inside };

    if inside.is_empty() {
        if is_signed {
            mask[Token::Minus as usize] = true;
        }
        // First hex digit must be non-zero (1..F)
        for d in 1..=15 {
            mask[Token::Hex0 as usize + d] = true;
        }
        return;
    }
    if has_minus && digits.is_empty() {
        for d in 1..=15 {
            mask[Token::Hex0 as usize + d] = true;
        }
        return;
    }
    if digits.len() < max_hex_digits {
        for d in 0..=15 {
            mask[Token::Hex0 as usize + d] = true;
        }
    }
    // Can close with `>`?
    let can_close = if has_minus {
        !digits.is_empty()
    } else if is_loc_ge8 {
        digits.len() >= 2 || (digits.len() == 1 && digits[0].hex_digit().unwrap_or(0) >= 8)
    } else {
        digits.len() >= 2
    };
    if can_close {
        mask[Token::RAngle as usize] = true;
    }
}

fn skip_complete_addr(slice: &[Token]) -> Option<&[Token]> {
    let first = *slice.first()?;
    if first.small_slot().is_some()
        || first.small_ctx().is_some()
        || first.small_loc().is_some()
        || first.small_hole().is_some()
        || first.small_lemma().is_some()
    {
        return Some(&slice[1..]);
    }
    if matches!(
        first,
        Token::SlotPlus | Token::CtxPlus | Token::LocPlus | Token::HolePlus | Token::LemPlus
    ) {
        if slice.get(1) != Some(&Token::LAngle) {
            return None;
        }
        let close = slice[2..].iter().position(|&t| t == Token::RAngle)?;
        return Some(&slice[3 + close..]);
    }
    None
}

fn is_complete_addr(slice: &[Token]) -> bool {
    matches!(skip_complete_addr(slice), Some(rest) if rest.is_empty())
}

fn is_complete_pos_lit(slice: &[Token]) -> bool {
    if slice.len() == 1 && matches!(slice[0].small_nat(), Some(1..=15)) {
        return true;
    }
    if slice.first() == Some(&Token::LAngle) && slice.last() == Some(&Token::RAngle) && slice.len() >= 4 {
        return true;
    }
    false
}

fn find_top_level_token(slice: &[Token], target: Token) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_angle = false;
    for (i, &t) in slice.iter().enumerate() {
        if t == Token::LAngle {
            in_angle = true;
        } else if t == Token::RAngle {
            in_angle = false;
        } else if !in_angle {
            if t == Token::LParen {
                depth += 1;
            } else if t == Token::RParen {
                depth = depth.saturating_sub(1);
            } else if depth == 0 && t == target {
                return Some(i);
            }
        }
    }
    None
}

fn skip_complete_term(slice: &[Token]) -> Option<&[Token]> {
    let first = *slice.first()?;
    if first == Token::LParen {
        let mut depth = 0usize;
        for (i, &t) in slice.iter().enumerate() {
            if t == Token::LParen {
                depth += 1;
            } else if t == Token::RParen {
                depth -= 1;
                if depth == 0 {
                    return Some(&slice[i + 1..]);
                }
            }
        }
        None
    } else if first == Token::LAngle {
        let close = slice[1..].iter().position(|&t| t == Token::RAngle)?;
        Some(&slice[2 + close..])
    } else if let Some(rest) = skip_complete_addr(slice) {
        Some(rest)
    } else if (first as usize) < USED_VOCAB_SIZE {
        Some(&slice[1..])
    } else {
        None
    }
}

fn is_complete_term(slice: &[Token]) -> bool {
    matches!(skip_complete_term(slice), Some(rest) if rest.is_empty())
}
