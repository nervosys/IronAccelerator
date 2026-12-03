//! # `ironaccelerator-nnapi`
//!
//! Android Neural Networks API backend. NNAPI (`libneuralnetworks.so`, a
//! stable NDK C ABI) is Android's vendor-neutral route to on-device NPUs and
//! DSPs: SoC vendors ship NNAPI drivers for their accelerators — Samsung for
//! the Exynos NPU, Google for the Tensor TPU, Qualcomm for Hexagon — and the
//! runtime always adds its own CPU implementation (`nnapi-reference`).
//!
//! - [`devices`] — each accelerator NNAPI exposes: name, driver version,
//!   type, feature level.
//! - [`Model`] → [`Compilation`] → [`Execution`] — the raw graph API:
//!   operands and [`sys::OperationCode`]s in, compiled for chosen devices,
//!   run on caller buffers. NNAPI implements the operations; this crate
//!   passes the graph through and adds none.
//!
//! Requires Android 10 (API 29) or later. NNAPI is deprecated as of Android
//! 15 but still ships and still reaches vendor drivers. Elsewhere the crate
//! builds and reports itself unavailable.
//!
//! The library is loaded at first use; `IRON_NNAPI_LIBDIR` names a directory
//! to try before the system loader.

#![warn(missing_docs)]

pub mod backend;
mod code;
pub mod drv;
pub mod sys;

pub use backend::{vendor_from_name, NnapiBackend, NNAPI_BACKEND};
pub use drv::{
    devices, feature_level_name, is_available, runtime_feature_level, Compilation, Device,
    Execution, Model, NnapiError, OperandType, Result,
};
pub use sys::{
    DeviceTypeCode, FuseCode, OperandCode, OperationCode, PreferenceCode, PriorityCode, ResultCode,
};

/// Registers the NNAPI backend with `reg`.
pub fn register(reg: &mut ironaccelerator_core::BackendRegistry) {
    reg.register(&NNAPI_BACKEND);
}
