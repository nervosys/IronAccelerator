//! NNAPI `Backend` impl: one descriptor per NNAPI device.

use ironaccelerator_core::{
    Backend, BackendKind, Capability, CapabilityFlags, ComputeTier, DeviceDescriptor, DeviceId,
    Result, Vendor,
};

use crate::drv::{feature_level_name, Device};
use crate::sys::DeviceTypeCode;

/// NNAPI backend handle; zero-sized.
pub struct NnapiBackend;
/// Process-wide NNAPI backend instance.
pub static NNAPI_BACKEND: NnapiBackend = NnapiBackend;

impl Backend for NnapiBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Nnapi
    }

    fn is_available(&self) -> bool {
        crate::drv::is_available()
    }

    fn enumerate(&self) -> Result<Vec<DeviceDescriptor>> {
        // Unavailable NNAPI is "no devices", as for every other backend.
        Ok(crate::drv::devices()
            .unwrap_or_default()
            .iter()
            .map(describe)
            .collect())
    }

    fn capabilities(&self, device: u32) -> Result<CapabilityFlags> {
        if !self.enumerate()?.iter().any(|d| d.id.ordinal == device) {
            return Err(ironaccelerator_core::Error::InvalidArgument(
                "nnapi device ordinal out of range",
            ));
        }
        Ok(flags())
    }
}

/// NNAPI does not report precisions per device. These are the operand types
/// every device must accept at feature level 3 (API 29) and later: fp32
/// tensors (which a driver may run relaxed to fp16), fp16 tensors and 8-bit
/// quantized tensors. Whether a device runs a given operation natively comes
/// from `Model::supported_operations`.
fn flags() -> CapabilityFlags {
    CapabilityFlags::FP32 | CapabilityFlags::FP16 | CapabilityFlags::INT8
}

/// Best-effort vendor from the device name, which drivers choose freely
/// (`google-edgetpu`, `qti-dsp`, …). Unmatched names are `Other`.
pub fn vendor_from_name(name: &str) -> Vendor {
    let n = name.to_ascii_lowercase();
    let starts = |p: &str| n.starts_with(p);
    if starts("samsung") || starts("exynos") || starts("eden") {
        Vendor::Samsung
    } else if starts("google") {
        Vendor::Google
    } else if starts("qti") || starts("qcom") || starts("qualcomm") {
        Vendor::Qualcomm
    } else if starts("arm") {
        Vendor::Arm
    } else {
        Vendor::Other
    }
}

pub(crate) fn describe(d: &Device) -> DeviceDescriptor {
    let tier = match d.kind {
        DeviceTypeCode::Cpu => ComputeTier::Baseline,
        _ => ComputeTier::Mobile,
    };
    DeviceDescriptor {
        id: DeviceId {
            backend: BackendKind::Nnapi,
            ordinal: d.index,
        },
        vendor: vendor_from_name(&d.name),
        name: d.name.clone(),
        arch: format!("nnapi-{}", feature_level_name(d.feature_level)),
        total_memory_bytes: 0,
        multiprocessor_count: 0,
        clock_khz: 0,
        capability: Capability {
            flags: flags(),
            tier,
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
    fn vendor_from_driver_names() {
        assert_eq!(vendor_from_name("google-edgetpu"), Vendor::Google);
        assert_eq!(vendor_from_name("qti-dsp"), Vendor::Qualcomm);
        assert_eq!(vendor_from_name("samsung-npu"), Vendor::Samsung);
        assert_eq!(vendor_from_name("eden-drv"), Vendor::Samsung);
        assert_eq!(vendor_from_name("armnn"), Vendor::Arm);
        assert_eq!(vendor_from_name("nnapi-reference"), Vendor::Other);
    }

    #[test]
    fn backend_reports_no_devices_when_unavailable() {
        if crate::drv::is_available() {
            return;
        }
        assert!(!NNAPI_BACKEND.is_available());
        assert!(NNAPI_BACKEND.enumerate().unwrap().is_empty());
        assert!(NNAPI_BACKEND.capabilities(0).is_err());
    }
}
