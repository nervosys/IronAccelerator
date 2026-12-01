//! # `ironaccelerator-tpu`
//!
//! Google TPU backend via the **PJRT** (Pretty Just Runtime) C plugin
//! interface. PJRT is the stable cross-framework TPU entry point — the
//! same ABI JAX and PyTorch/XLA use. The backend dynamically loads
//! `pjrt_c_api_tpu_plugin.so` (or `libtpu.so` on older images) and calls
//! `GetPjrtApi` to confirm the plugin is usable; the attached TPU chips are
//! enumerated from the Cloud TPU VM environment (`TPU_*` variables) rather
//! than through a `PJRT_Client`. No other PJRT entry point is bound.
//!
//! Enumeration is all we need at the backend-trait level; compilation and
//! execution sit on top of a `StableHLO` graph that the higher layers
//! build and hand back through PJRT. That machinery lives in a follow-on
//! crate and is not part of 1.1.
//!
//! Hosts without the PJRT plugin — i.e. every machine that is not a
//! Cloud TPU VM or a `libtpu`-provisioned GKE pod — get an unavailable
//! backend and an empty device list.

#![warn(missing_docs)]
#![allow(clippy::missing_safety_doc)]

pub mod backend;
pub mod drv;

pub use backend::{TpuBackend, TPU_BACKEND};

/// Registers the TPU backend with `reg`.
pub fn register(reg: &mut ironaccelerator_core::BackendRegistry) {
    reg.register(&TPU_BACKEND);
}
