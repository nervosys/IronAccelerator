//! Core ML `Backend` impl: one descriptor per Core ML compute device, in
//! Core ML's order. The Neural Engine is the device this backend exists for;
//! the CPU and GPU entries describe where else Core ML may place work.

use ironaccelerator_core::{
    Backend, BackendKind, Capability, CapabilityFlags, ComputeTier, DeviceDescriptor, DeviceId,
    Result, Vendor,
};

use crate::model::{ComputeDevice, ComputeDeviceKind};

/// Core ML backend handle; zero-sized.
pub struct CoreMlBackend;
/// Process-wide Core ML backend instance.
pub static COREML_BACKEND: CoreMlBackend = CoreMlBackend;

impl Backend for CoreMlBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::CoreMl
    }

    fn is_available(&self) -> bool {
        crate::is_available()
    }

    fn enumerate(&self) -> Result<Vec<DeviceDescriptor>> {
        Ok(crate::compute_devices()
            .into_iter()
            .enumerate()
            .map(|(i, d)| describe(i as u32, &d))
            .collect())
    }

    fn capabilities(&self, device: u32) -> Result<CapabilityFlags> {
        crate::compute_devices()
            .get(device as usize)
            .map(|d| flags_for(d.kind))
            .ok_or(ironaccelerator_core::Error::InvalidArgument(
                "coreml device ordinal out of range",
            ))
    }
}

/// Capability bits per device kind. Core ML does not report precisions per
/// device; these are the element types each unit runs natively (the Neural
/// Engine computes in FP16 and accepts INT8-quantized weights).
pub(crate) fn flags_for(kind: ComputeDeviceKind) -> CapabilityFlags {
    match kind {
        ComputeDeviceKind::NeuralEngine => {
            CapabilityFlags::ANE
                | CapabilityFlags::FP16
                | CapabilityFlags::INT8
                | CapabilityFlags::UNIFIED_MEMORY
        }
        ComputeDeviceKind::Gpu => {
            CapabilityFlags::FP32 | CapabilityFlags::FP16 | CapabilityFlags::UNIFIED_MEMORY
        }
        ComputeDeviceKind::Cpu => CapabilityFlags::FP32 | CapabilityFlags::FP16,
    }
}

pub(crate) fn describe(ordinal: u32, d: &ComputeDevice) -> DeviceDescriptor {
    let (name, arch) = match d.kind {
        ComputeDeviceKind::NeuralEngine => (
            match d.neural_engine_cores {
                Some(n) => format!("Apple Neural Engine ({n} cores)"),
                None => "Apple Neural Engine".to_string(),
            },
            "ane",
        ),
        ComputeDeviceKind::Gpu => ("Apple GPU (Core ML)".to_string(), "coreml-gpu"),
        ComputeDeviceKind::Cpu => ("Apple CPU (Core ML)".to_string(), "coreml-cpu"),
    };
    DeviceDescriptor {
        id: DeviceId {
            backend: BackendKind::CoreMl,
            ordinal,
        },
        vendor: Vendor::Apple,
        name,
        arch: arch.to_string(),
        total_memory_bytes: 0,
        multiprocessor_count: d.neural_engine_cores.unwrap_or(0),
        clock_khz: 0,
        capability: Capability {
            flags: flags_for(d.kind),
            tier: ComputeTier::Mobile,
            fp16_tflops: None,
            fp8_tflops: None,
            mem_bandwidth_gbs: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neural_engine_descriptor_carries_ane_and_core_count() {
        let d = describe(
            0,
            &ComputeDevice {
                kind: ComputeDeviceKind::NeuralEngine,
                neural_engine_cores: Some(16),
            },
        );
        assert_eq!(d.name, "Apple Neural Engine (16 cores)");
        assert_eq!(d.multiprocessor_count, 16);
        assert!(d.capability.flags.contains(CapabilityFlags::ANE));
        assert!(!flags_for(ComputeDeviceKind::Gpu).contains(CapabilityFlags::ANE));
        assert_eq!(d.vendor, Vendor::Apple);
    }

    #[test]
    fn out_of_range_ordinal_is_rejected() {
        assert!(COREML_BACKEND.capabilities(u32::MAX).is_err());
    }
}
