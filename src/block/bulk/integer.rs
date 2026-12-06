//! Execute short, register-only induction loops in batches.

use super::{finish_direct_to, go_tlb, invoke, pc_of, Chain, Plan, STEPS};
use crate::block::{is_cond_branch, sx32, taken, StepBus};
use crate::hart::{FastTlb, Hart};
use crate::insn::{DInsn, Op, Step};

fn increment(d: &DInsn) -> bool {
    matches!(d.op, Op::Addi | Op::Addiw) && d.rd != 0 && d.rs1 == d.rd
}

pub(super) fn plan(ops: &[DInsn]) -> Option<Plan> {
    let (branch, body) = ops.split_last()?;
    if !(1..=2).contains(&body.len())
        || !is_cond_branch(branch.op)
        || branch.rs1 == branch.rs2
        || branch.off.wrapping_add(branch.imm) != body[0].off
    {
        return None;
    }
    let registers = [branch.rs1, branch.rs2];
    let at = body
        .iter()
        .position(|d| increment(d) && d.imm != 0 && registers.contains(&d.rd))?;
    let counter = &body[at];
    let word = counter.op == Op::Addiw;
    let reversed = counter.rd == branch.rs2;
    if body.len() == 2 {
        let extra = &body[at ^ 1];
        if extra.rd == 0 || registers.contains(&extra.rd) {
            return None;
        }
        let operands = (extra.rs1, extra.rs2);
        let forward = (extra.rd, counter.rd);
        let backward = (counter.rd, extra.rd);
        let affine = match extra.op {
            Op::Add | Op::Addw => operands == forward || operands == backward,
            Op::Sub | Op::Subw => operands == forward,
            _ => false,
        };
        // A 64-bit accumulator cannot use a 32-bit modular sum across a
        // sign-extension boundary. Word accumulators only see the low bits.
        if !increment(extra) && (!affine || word && matches!(extra.op, Op::Add | Op::Sub)) {
            return None;
        }
    }

    macro_rules! select {
        ($op:ident, $word:literal, $reversed:literal) => {
            match (body.len(), at) {
                (1, _) => step::<{ Op::$op as u8 }, $word, $reversed, 2, 0> as Step,
                (2, 0) => step::<{ Op::$op as u8 }, $word, $reversed, 3, 0> as Step,
                _ => step::<{ Op::$op as u8 }, $word, $reversed, 3, 1> as Step,
            }
        };
        ($op:ident) => {
            match (word, reversed) {
                (false, false) => select!($op, false, false),
                (false, true) => select!($op, false, true),
                (true, false) => select!($op, true, false),
                (true, true) => select!($op, true, true),
            }
        };
    }
    let step = match branch.op {
        Op::Beq => select!(Beq),
        Op::Bne => select!(Bne),
        Op::Blt => select!(Blt),
        Op::Bge => select!(Bge),
        Op::Bltu => select!(Bltu),
        Op::Bgeu => select!(Bgeu),
        _ => return None,
    };
    let mut inverse = 0;
    if branch.op == Op::Bne {
        let stride = counter.imm as u64;
        let odd = stride >> stride.trailing_zeros();
        // Invert the odd part modulo 2^64. Each iteration doubles the
        // number of valid low bits, starting with the low bit of 1.
        inverse = 1u64;
        for _ in 0..6 {
            inverse = inverse.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(inverse)));
        }
    }
    Some(Plan {
        len: ops.len(),
        data: inverse as usize,
        step,
    })
}

#[inline(always)]
fn word_result<const WORD: bool>(value: u64) -> u64 {
    if WORD {
        sx32(value as u32)
    } else {
        value
    }
}

#[inline(always)]
fn repeats<const OP: u8, const REVERSED: bool>(value: u64, bound: u64) -> bool {
    if REVERSED {
        taken::<OP>(bound, value)
    } else {
        taken::<OP>(value, bound)
    }
}

/// Solve start + n * stride == bound in the register's modular arithmetic.
/// If the difference is outside the stride's residue class, the loop cannot
/// reach the bound in this or any later batch.
#[inline(always)]
fn until_equal<const WORD: bool>(
    start: u64,
    bound: u64,
    stride: u64,
    inverse: u64,
    limit: u64,
) -> u64 {
    if word_result::<WORD>(bound) != bound {
        return limit;
    }
    let mask = if WORD { u64::from(u32::MAX) } else { u64::MAX };
    let shift = stride.trailing_zeros();
    let diff = bound.wrapping_sub(start) & mask;
    if diff & ((1u64 << shift) - 1) != 0 {
        return limit;
    }
    let reduced = mask >> shift;
    let steps = (diff >> shift).wrapping_mul(inverse) & reduced;
    // A solution of zero means the next equality is one complete period away.
    let steps = if steps == 0 {
        reduced.saturating_add(1)
    } else {
        steps
    };
    steps.min(limit)
}

#[inline(never)]
unsafe fn step<
    const OP: u8,
    const WORD: bool,
    const REVERSED: bool,
    const LEN: usize,
    const AT: usize,
>(
    chain: Chain,
    tlb: *mut FastTlb,
    h: &mut Hart,
    bus: StepBus,
    d: *const DInsn,
    fa: u64,
    fb: u64,
) -> u64 {
    let branch = &*d.add(LEN - 1);
    let k = u64::from(branch.index) + 1;
    let left = chain.left(h);
    if left <= k {
        return invoke(STEPS[(*d).op as usize], chain, tlb, h, bus, d, fa, fb);
    }
    // Complete at most the iterations the scalar closing branch could admit.
    // The cap keeps the triangular factor below the arithmetic width.
    let limit = (1 + (left - k).div_ceil(LEN as u64)).min(1 << 20);
    let counter = &*d.add(AT);
    let start = h.rx_u(counter.rd);
    let stride = counter.imm as u64;
    let bound = h.rx_u(if REVERSED { branch.rs1 } else { branch.rs2 });
    let count = if OP == Op::Bne as u8 {
        until_equal::<WORD>(start, bound, stride, (*d).link.get() as u64, limit)
    } else if OP == Op::Beq as u8 {
        1 + u64::from(repeats::<OP, REVERSED>(
            word_result::<WORD>(start.wrapping_add(stride)),
            bound,
        ))
    } else {
        let mut count = 1;
        let mut value = word_result::<WORD>(start.wrapping_add(stride));
        while count < limit && repeats::<OP, REVERSED>(value, bound) {
            value = word_result::<WORD>(value.wrapping_add(stride));
            count += 1;
        }
        count
    };

    let value = word_result::<WORD>(start.wrapping_add(stride.wrapping_mul(count)));
    h.set_x(counter.rd, value);
    if LEN == 3 {
        let extra = &*d.add(AT ^ 1);
        let delta = if increment(extra) {
            (extra.imm as u64).wrapping_mul(count)
        } else {
            let first = if AT == 0 {
                start.wrapping_add(stride)
            } else {
                start
            };
            let triangular = count * (count - 1) / 2;
            first
                .wrapping_mul(count)
                .wrapping_add(stride.wrapping_mul(triangular))
        };
        let old = h.rx_u(extra.rd);
        let out = if matches!(extra.op, Op::Sub | Op::Subw) {
            old.wrapping_sub(delta)
        } else {
            old.wrapping_add(delta)
        };
        let out = if matches!(extra.op, Op::Addiw | Op::Addw | Op::Subw) {
            sx32(out as u32)
        } else {
            out
        };
        h.set_x(extra.rd, out);
    }
    let state = Chain::enter(h, chain.pc(h), left - (count - 1) * LEN as u64);
    let last = h.rx_u((*d.add(LEN - 2)).rd);
    if repeats::<OP, REVERSED>(value, bound) {
        let target = pc_of(state, h, d);
        finish_direct_to(state, tlb, h, bus, branch, k, target, last, last)
    } else {
        go_tlb(state, tlb, h, bus, d.add(LEN), last, last)
    }
}
