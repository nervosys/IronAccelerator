//! # `ironaccelerator-rocm`
//!
//! ROCm / HIP backend. Targets the ROCm 6.x / 7.x API surface (Linux ROCm or
//! the Windows HIP SDK) and the AMD datacenter accelerator stack:
//!
//! - **HIP** driver + runtime (analogous to CUDA driver/runtime)
//! - **hipBLAS / hipBLASLt** — dense matmul, FP8 on CDNA3+
//! - **MIOpen** — convolution + fused kernels (cuDNN analogue)
//! - **rocFFT, rocRAND, rocSPARSE, rocSOLVER**
//! - **RCCL** — collective comms (NCCL analogue)
//! - **Composable Kernel** — tunable templates (CUTLASS analogue)
//!
//! ## Status
//!
//! Safe HIP driver wrappers (`drv`), `cudarc_compat`-shaped drop-in surface
//! (`hip_compat`), HIPRTC kernel compilation with a race-free in-memory and
//! on-disk code-object cache (`kernel`), a three-tier lock-free memory pool
//! (`pool`), hipBLAS / hipBLASLt matmul wrappers (`blas`), and MIOpen handle
//! plumbing (`miopen`). Device paths compile and are unit-tested where a
//! GPU-less host permits, awaiting an AMD GPU runner for live validation.

#![warn(missing_docs)]
#![allow(
    clippy::missing_safety_doc,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

pub mod backend;
pub mod blas;
pub mod drv;
pub mod hip_compat;
pub mod kernel;
pub mod miopen;
pub mod pool;

pub use backend::{RocmBackend, ROCM_BACKEND};

/// Registers the ROCm backend with `reg`.
pub fn register(reg: &mut ironaccelerator_core::BackendRegistry) {
    // Force the Lazy and hand the registry the inner `'static` reference.
    let b: &'static backend::RocmBackend = &ROCM_BACKEND;
    reg.register(b);
}
