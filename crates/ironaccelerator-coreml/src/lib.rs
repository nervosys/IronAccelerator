//! # `ironaccelerator-coreml`
//!
//! Apple Core ML backend. Core ML is the only public route to the **Apple
//! Neural Engine** (ANE); it also schedules onto the CPU and GPU. This crate
//! stays at the driver line:
//!
//! - [`compute_devices`] — the compute devices Core ML can use
//!   (`+[MLModel availableComputeDevices]`), including the Neural Engine and
//!   its core count. macOS 14+ / iOS 17+; empty on older releases.
//! - [`Model`] — load a compiled `.mlmodelc` with a chosen [`ComputeUnits`]
//!   set, read its input / output signature, and run it on caller-supplied
//!   multi-array bytes. [`compile_model`] turns a `.mlmodel` / `.mlpackage`
//!   into a `.mlmodelc`.
//!
//! Core ML models are ahead-of-time artifacts, like Neuron NEFFs or QNN
//! context binaries: this crate loads and runs them and writes no layers or
//! kernels of its own. Producing a model (coremltools, Create ML) happens
//! upstream.
//!
//! Everything Apple-specific is gated behind `cfg(target_vendor = "apple")`.
//! On other targets the crate builds, [`is_available`] is `false`,
//! [`compute_devices`] is empty and [`Model::load`] returns
//! [`CoreMlError::Unavailable`].

#![warn(missing_docs)]

pub mod backend;
mod model;

#[cfg(target_vendor = "apple")]
mod imp;

pub use backend::{CoreMlBackend, COREML_BACKEND};
pub use model::{
    compile_model, compute_devices, is_available, ArrayDType, ComputeDevice, ComputeDeviceKind,
    ComputeUnits, CoreMlError, FeatureInfo, FeatureKind, Model, MultiArray, MultiArrayRef,
};

/// Registers the Core ML backend with `reg`.
pub fn register(reg: &mut ironaccelerator_core::BackendRegistry) {
    reg.register(&COREML_BACKEND);
}
