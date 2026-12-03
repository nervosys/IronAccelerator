//! Vulkan `Backend` impl. Enumerates physical devices via a process-wide
//! Vulkan 1.3 instance; reports unavailable when `libvulkan` cannot be loaded.

use ironaccelerator_core::{
    Backend, BackendKind, Capability, CapabilityFlags, ComputeTier, DeviceDescriptor, DeviceId,
    Result, Vendor,
};

/// Vulkan backend handle; zero-sized.
pub struct VulkanBackend;
/// Process-wide Vulkan backend instance.
pub static VULKAN_BACKEND: VulkanBackend = VulkanBackend;

impl Backend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn is_available(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            !crate::drv::enumerate().is_empty()
        }
        #[cfg(target_arch = "wasm32")]
        {
            false
        }
    }

    fn enumerate(&self) -> Result<Vec<DeviceDescriptor>> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let pds = crate::drv::enumerate();
            Ok(pds.into_iter().map(describe).collect())
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(Vec::new())
        }
    }

    fn capabilities(&self, device: u32) -> Result<CapabilityFlags> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            crate::drv::enumerate()
                .into_iter()
                .find(|pd| pd.ordinal == device)
                .map(|pd| flags_for(&pd))
                .ok_or(ironaccelerator_core::Error::InvalidArgument(
                    "vulkan physical-device ordinal out of range",
                ))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = device;
            Err(ironaccelerator_core::Error::BackendUnavailable("vulkan"))
        }
    }
}

/// Translate probed Vulkan features into the common flag space.
///
/// `VK_KHR_cooperative_matrix` maps to `WMMA` — wavefront matrix-multiply ops
/// are exactly what it exposes — but deliberately *not* to `TENSOR_CORES`.
/// That bit means dedicated matrix silicon (Volta+, CDNA, AMX), and the
/// extension can be implemented on general ALUs, so presence alone does not
/// establish it.
#[cfg(not(target_arch = "wasm32"))]
fn flags_for(pd: &crate::drv::PhysicalDevice) -> CapabilityFlags {
    let mut flags = CapabilityFlags::FP32 | CapabilityFlags::MULTI_STREAM;
    if pd.shader_float16 {
        flags |= CapabilityFlags::FP16;
    }
    if pd.shader_int8 {
        flags |= CapabilityFlags::INT8;
    }
    if pd.cooperative_matrix {
        flags |= CapabilityFlags::WMMA;
    }
    flags
}

#[cfg(not(target_arch = "wasm32"))]
fn describe(pd: crate::drv::PhysicalDevice) -> DeviceDescriptor {
    use ash::vk;

    let vendor = vendor_from_id(pd.vendor_id);

    let tier = match (pd.device_type, vendor) {
        (vk::PhysicalDeviceType::DISCRETE_GPU, _) => ComputeTier::Consumer,
        (vk::PhysicalDeviceType::INTEGRATED_GPU, _) => ComputeTier::Mobile,
        _ => ComputeTier::Baseline,
    };

    let flags = flags_for(&pd);

    let arch = format!(
        "vk{}.{}",
        vk::api_version_major(pd.api_version),
        vk::api_version_minor(pd.api_version),
    );

    DeviceDescriptor {
        id: DeviceId {
            backend: BackendKind::Vulkan,
            ordinal: pd.ordinal,
        },
        vendor,
        name: pd.name,
        arch,
        total_memory_bytes: pd.heap_size_bytes,
        multiprocessor_count: 0,
        clock_khz: 0,
        capability: Capability {
            flags,
            tier,
            fp16_tflops: None,
            fp8_tflops: None,
            mem_bandwidth_gbs: None,
        },
    }
}

/// Map `VkPhysicalDeviceProperties::vendorID` to a [`Vendor`]. PCI vendors
/// use their PCI-SIG ID; Arm (`0x13B5`) and Qualcomm (`0x5143`) use theirs
/// too even though their GPUs are not PCI devices. Samsung's Xclipse GPUs
/// (AMD RDNA licensees) report Samsung's ID, `0x144D`.
#[cfg(not(target_arch = "wasm32"))]
fn vendor_from_id(id: u32) -> Vendor {
    match id {
        0x10DE => Vendor::Nvidia,
        0x1002 | 0x1022 => Vendor::Amd,
        0x8086 => Vendor::Intel,
        0x106B => Vendor::Apple,
        0x5143 => Vendor::Qualcomm,
        0x13B5 => Vendor::Arm,
        0x144D => Vendor::Samsung,
        _ => Vendor::Other,
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod vendor_tests {
    use super::*;

    #[test]
    fn vendor_ids_map_to_vendors() {
        assert_eq!(vendor_from_id(0x10DE), Vendor::Nvidia);
        assert_eq!(vendor_from_id(0x1002), Vendor::Amd);
        assert_eq!(vendor_from_id(0x13B5), Vendor::Arm);
        assert_eq!(vendor_from_id(0x144D), Vendor::Samsung);
        assert_eq!(vendor_from_id(0x5143), Vendor::Qualcomm);
        assert_eq!(vendor_from_id(0x106B), Vendor::Apple);
        assert_eq!(vendor_from_id(0x1010), Vendor::Other);
    }
}
