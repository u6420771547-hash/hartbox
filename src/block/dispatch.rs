//! Prepare the next threaded dispatch while the current handler is running.

use super::Chain;
use crate::bus::Bus;
use crate::hart::{FastTlb, Hart};
use crate::insn::{DInsn, Step};

pub(super) const PRELOAD_OPERANDS: bool = cfg!(all(
    target_arch = "aarch64",
    target_endian = "little",
    not(feature = "counters")
));

/// A threaded handler carries the bus pointer on portable targets. ARM64
/// uses that argument for predecoded operands and reads the bus from the
/// hart on the paths that need it.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct StepBus {
    #[cfg(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters")))]
    packed: u64,
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters"))))]
    bus: *mut Bus,
}

impl StepBus {
    #[inline(always)]
    pub(crate) fn enter(_hart: &mut Hart, bus: &mut Bus) -> Self {
        #[cfg(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters")))]
        {
            _hart.step_bus = bus;
            Self { packed: 0 }
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters"))))]
        { Self { bus } }
    }

    /// Valid while the active chain holds the original borrow from `enter`.
    #[inline(always)]
    pub(crate) fn get(self, _hart: &Hart) -> *mut Bus {
        #[cfg(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters")))]
        { _hart.step_bus }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters"))))]
        { self.bus }
    }

    #[inline(always)]
    pub(super) fn packed(self) -> u64 {
        #[cfg(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters")))]
        { self.packed }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters"))))]
        { 0 }
    }

    #[inline(always)]
    fn with_operands(self, _packed: u64) -> Self {
        #[cfg(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters")))]
        { Self { packed: _packed } }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters"))))]
        { self }
    }
}

pub(crate) struct Dispatch {
    step: Step,
    instruction: *const DInsn,
    operands: u64,
}

impl Dispatch {
    #[inline(always)]
    pub(crate) unsafe fn run(
        self,
        chain: Chain,
        tlb: *mut FastTlb,
        hart: &mut Hart,
        bus: StepBus,
        preceding: u64,
        second_preceding: u64,
    ) -> u64 {
        (self.step)(
            chain, tlb, hart, bus.with_operands(self.operands), self.instruction,
            preceding, second_preceding,
        )
    }
}

/// A fallback into a scalar step or the first dispatch from a linked edge.
#[inline(always)]
pub(crate) unsafe fn invoke(
    step: Step,
    chain: Chain,
    tlb: *mut FastTlb,
    hart: &mut Hart,
    bus: StepBus,
    d: *const DInsn,
    preceding: u64,
    second_preceding: u64,
) -> u64 {
    let operands = if PRELOAD_OPERANDS {
        d.cast::<u64>().read()
    } else {
        0
    };
    Dispatch {
        step,
        instruction: d,
        operands,
    }
    .run(chain, tlb, hart, bus, preceding, second_preceding)
}

/// ARM64 dispatch carries these fields in the bus argument register.
#[inline(always)]
pub(super) unsafe fn operands(d: *const DInsn, packed: u64) -> (u8, u8, u8, i32) {
    if PRELOAD_OPERANDS {
        (
            packed as u8,
            (packed >> 8) as u8,
            (packed >> 16) as u8,
            (packed >> 32) as i32,
        )
    } else {
        let d = &*d;
        (d.rd, d.rs1, d.rs2, d.imm)
    }
}

#[inline(always)]
pub(super) unsafe fn index(d: *const DInsn, packed: u64) -> u64 {
    if PRELOAD_OPERANDS {
        u64::from((packed >> 24) as u8)
    } else {
        u64::from((*d).index)
    }
}

/// Load the next handler at the top of each step to overlap the branch target
/// load with the work in the current instruction. On ARM64, the same pair
/// load brings in the handler and its operands. Advancing the pointer is
/// independent of the load, and a branch or slow path can still use `d`.
macro_rules! pre_fn {
    ($name:ident, $count:literal) => {
        #[inline(always)]
        pub(crate) unsafe fn $name(d: *const DInsn) -> Dispatch {
            #[cfg(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters")))]
            {
                use std::mem::{offset_of, size_of};
                const _: () = {
                    assert!(offset_of!(DInsn, rd) == 0);
                    assert!(offset_of!(DInsn, rs1) == 1);
                    assert!(offset_of!(DInsn, rs2) == 2);
                    assert!(offset_of!(DInsn, index) == 3);
                    assert!(offset_of!(DInsn, imm) == 4);
                    assert!(offset_of!(DInsn, step) == 8);
                    assert!(size_of::<DInsn>() == 32 && std::mem::align_of::<DInsn>() >= 8);
                };
                let instruction = d.add($count);
                let operands: u64;
                let step: usize;
                core::arch::asm!(
                    "ldp {operands}, {step}, [{current}, #{offset}]",
                    current = in(reg) d,
                    operands = lateout(reg) operands,
                    step = lateout(reg) step,
                    offset = const $count * size_of::<DInsn>(),
                    options(readonly, nostack, preserves_flags),
                );
                Dispatch { step: std::mem::transmute::<usize, Step>(step), instruction, operands }
            }
            #[cfg(not(all(target_arch = "aarch64", target_endian = "little", not(feature = "counters"))))]
            {
                let instruction = d.add($count);
                #[cfg(feature = "counters")]
                let step = super::go_tlb as Step;
                #[cfg(not(feature = "counters"))]
                let step = (*instruction).step.unwrap_unchecked();
                Dispatch { step, instruction, operands: 0 }
            }
        }
    };
}

pre_fn!(pre1, 1);
pre_fn!(pre2, 2);
pre_fn!(pre3, 3);
pre_fn!(pre4, 4);
pre_fn!(pre5, 5);
pre_fn!(pre6, 6);
pre_fn!(pre7, 7);
pre_fn!(pre8, 8);
