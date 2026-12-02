//! # `ironaccelerator-metal`
//!
//! Apple Metal compute backend: device enumeration, [`ComputeDevice`](ironaccelerator_core::ComputeDevice)
//! submission (`compute::Context`), and an `MTLHeap`-backed `pool::MemPool`.
//! Apple-specific Metal bindings are gated behind `cfg(target_vendor = "apple")`
//! so the workspace builds cleanly on non-Apple hosts.

#![warn(missing_docs)]
#![allow(clippy::missing_safety_doc)]

pub mod backend;
pub mod pool;

#[cfg(target_vendor = "apple")]
pub mod compute;
#[cfg(target_vendor = "apple")]
pub mod drv;

pub use backend::{MetalBackend, METAL_BACKEND};
#[cfg(target_vendor = "apple")]
pub use compute::Context;

/// Registers the Metal backend with `reg`.
pub fn register(reg: &mut ironaccelerator_core::BackendRegistry) {
    reg.register(&METAL_BACKEND);
}
