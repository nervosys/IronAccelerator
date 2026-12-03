//! # IronAccelerator
//!
//! Low-level, hardware-agnostic Rust interface over CUDA, ROCm, Metal, and
//! other accelerators. This facade crate re-exports each backend behind a
//! feature flag and exposes a `Runtime` that surveys the backends and devices
//! reachable from this process. Most CUDA users will pull in
//! [`ironaccelerator-cuda`](::ironaccelerator_cuda) directly — it doubles as a
//! [drop-in replacement for cudarc](::ironaccelerator_cuda::cudarc_compat)
//! that's measurably faster on every host-side hot path.
//!
//! ## Crate layout
//!
//! | crate                       | purpose                                                    |
//! |-----------------------------|------------------------------------------------------------|
//! | `ironaccelerator-core`      | shared types, errors, capability flags                     |
//! | `ironaccelerator-cuda-sys`  | clean-room CUDA 13.2 FFI + dynamic loader (no link deps)   |
//! | `ironaccelerator-cuda`      | safe CUDA driver wrappers + cudarc-shaped compatibility    |
//! | `ironaccelerator-rocm`      | safe ROCm/HIP driver wrappers (same fast-path pattern)     |
//! | `ironaccelerator-metal`     | Apple Metal compute (`ComputeDevice`)                      |
//! | `ironaccelerator-qnn`       | Qualcomm Hexagon NPU (QNN AOT graph substrate)             |
//! | `ironaccelerator-vulkan`    | Vulkan compute: enumerate, buffers, SPIR-V pipeline, dispatch |
//! | `ironaccelerator-dx12`      | Direct3D 12 compute: enumerate, buffers, DXIL pipeline, dispatch |
//! | `ironaccelerator-opengl`    | OpenGL 4.3+ compute-shader fallback (host-bound GL context) |
//! | `ironaccelerator-webgpu`    | browser/WASM adapter binding (host owns the `GPUDevice`)   |
//! | `ironaccelerator-levelzero` | Intel GPU/NPU via Level Zero (`ComputeDevice`)             |
//! | `ironaccelerator-tpu`       | Google TPU via PJRT plugin (probe/enumerate)               |
//! | `ironaccelerator-neuron`    | AWS Trainium/Inferentia via libnrt (probe + NEFF load/exec) |
//! | `ironaccelerator-fpga`      | AMD/Xilinx FPGA via XRT (probe/enumerate)                  |
//! | `ironaccelerator-coreml`    | Apple Neural Engine / CPU / GPU via Core ML (probe + `.mlmodelc` load/run) |
//! | `ironaccelerator-nnapi`     | Android NPUs / DSPs via NNAPI (probe + raw model/compile/execute) |
//!
//! ## Native vs browser
//!
//! On native hosts the GPU backends talk to the platform driver directly:
//! CUDA and ROCm for the vendor stacks, Vulkan for cross-vendor compute,
//! Metal on Apple, D3D12 on Windows, OpenGL as the legacy fallback.
//! `ironaccelerator-webgpu` is the browser path only — on native it reaches
//! nothing the others do not, so it does not try.
//!
//! ## Mobile SoCs
//!
//! | SoC | GPU | NPU |
//! |-----|-----|-----|
//! | Apple A / M series (iOS, macOS) | `metal` | `coreml` (Neural Engine) |
//! | Samsung Exynos (Android) | `vulkan` (Xclipse, Mali) | `nnapi` |
//! | Qualcomm Snapdragon (Android, Windows on Arm) | `vulkan` (Adreno) | `qnn` (Hexagon) or `nnapi` |
//! | Google Tensor (Android) | `vulkan` | `nnapi` (Tensor TPU) |
//!
//! Every backend in that table compiles for `aarch64-apple-ios` or
//! `aarch64-linux-android`; CI checks both.
//!
//! ## One compute surface across backends
//!
//! The Vulkan, D3D12, OpenGL, Metal, and Level Zero backends implement
//! [`ComputeDevice`](ironaccelerator_core::ComputeDevice), so a generic routine
//! — upload → build a pipeline from backend-native bytecode → dispatch →
//! download — runs unchanged on any of them. See the `unified_compute` test for
//! a single function driven across Vulkan and D3D12.
//!
//! ## Scope
//!
//! IronAccelerator stops at the driver. Workload descriptors, execution-strategy
//! selection, tensor descriptors, quantization schemes, and the accelerator
//! ontology used to rank kernel strategies live in the inference engine on top
//! ([IronWorks](https://github.com/nervosys/ironworks)) — not here.
//!
//! ## Direct CUDA usage (recommended for CUDA-only consumers)
//!
//! ```no_run
//! use ironaccelerator_cuda::cudarc_compat::*;
//!
//! let dev = CudaDevice::new(0)?;
//! let stream = dev.default_stream();
//! let xs = stream.htod_copy(vec![1.0f32, 2.0, 3.0])?;
//! let out = stream.dtoh_sync_copy(&xs)?;
//! # Ok::<(), DriverError>(())
//! ```
//!
//! ## Cross-backend device survey (this facade)
//!
//! ```no_run
//! use ironaccelerator::prelude::*;
//!
//! let runtime = ironaccelerator::init();
//! for dev in runtime.devices_with(CapabilityFlags::FP8_E4M3) {
//!     println!("{} ({}) — {:?}", dev.name, dev.arch, dev.id.backend);
//! }
//! ```
//!
//! Note: the survey covers backends that implement
//! [`ironaccelerator_core::Backend`]. The CUDA crate intentionally does **not**
//! — it ships only driver wrappers. Use the CUDA crate directly when you want
//! fine-grained driver control or the cudarc-shaped API.

#![warn(missing_docs)]
pub use ironaccelerator_core as core;

#[cfg(feature = "coreml")]
pub use ironaccelerator_coreml as coreml;
#[cfg(feature = "cuda")]
pub use ironaccelerator_cuda as cuda;
#[cfg(feature = "dx12")]
pub use ironaccelerator_dx12 as dx12;
#[cfg(feature = "fpga")]
pub use ironaccelerator_fpga as fpga;
#[cfg(feature = "levelzero")]
pub use ironaccelerator_levelzero as levelzero;
#[cfg(feature = "metal")]
pub use ironaccelerator_metal as metal;
#[cfg(feature = "neuron")]
pub use ironaccelerator_neuron as neuron;
#[cfg(feature = "nnapi")]
pub use ironaccelerator_nnapi as nnapi;
#[cfg(feature = "opengl")]
pub use ironaccelerator_opengl as opengl;
#[cfg(feature = "qnn")]
pub use ironaccelerator_qnn as qnn;
#[cfg(feature = "rocm")]
pub use ironaccelerator_rocm as rocm;
#[cfg(feature = "tpu")]
pub use ironaccelerator_tpu as tpu;
#[cfg(feature = "vulkan")]
pub use ironaccelerator_vulkan as vulkan;
#[cfg(feature = "webgpu")]
pub use ironaccelerator_webgpu as webgpu;

/// Common imports: core traits, device types and error types.
pub mod prelude {
    pub use ironaccelerator_core::{
        Backend, BackendKind, Capability, CapabilityFlags, ComputeDevice, ComputeTier, DType,
        Device, DeviceDescriptor, DeviceId, Error, LaunchDims, MemoryKind, Result, Vendor,
    };
}

mod runtime;
pub use runtime::{init, Runtime};
