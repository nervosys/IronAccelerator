//! # `ironaccelerator-tpu`
//!
//! Google TPU backend via the **PJRT** (Pretty Just Runtime) C plugin
//! interface. PJRT is the stable cross-framework TPU entry point — the
//! same ABI JAX and PyTorch/XLA use.
//!
//! - [`drv`] dynamically loads `IRON_PJRT_PLUGIN`, `pjrt_c_api_tpu_plugin.so`,
//!   or `libtpu.so`, calls `GetPjrtApi`, and reads Cloud TPU VM environment
//!   topology (`TPU_*` variables) for lightweight planner enumeration.
//! - [`pjrt`] binds the `PJRT_Api` C-API function table (`PJRT_Client_Create`,
//!   `PJRT_Client_Devices`, `PJRT_Client_Compile`,
//!   `PJRT_LoadedExecutable_Execute`, `PJRT_Client_BufferFromHostBuffer`,
//!   `PJRT_Buffer_ToHostBuffer`) so callers can enumerate live PJRT devices
//!   and compile/execute serialised StableHLO or HLO modules directly.
//!
//! Hosts without a PJRT plugin get an unavailable backend and an empty device
//! list.

#![warn(missing_docs)]
#![allow(clippy::missing_safety_doc)]

pub mod backend;
pub mod drv;
pub mod pjrt;

pub use backend::{TpuBackend, TPU_BACKEND};

/// Registers the TPU backend with `reg`.
pub fn register(reg: &mut ironaccelerator_core::BackendRegistry) {
    reg.register(&TPU_BACKEND);
}
