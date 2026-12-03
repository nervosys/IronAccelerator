//! OpenGL `Backend` impl. Reports unavailable until a GL 4.3+ compute-capable
//! context has been bound via [`crate::bind_current_context`].

use ironaccelerator_core::{
    Backend, BackendKind, Capability, CapabilityFlags, ComputeTier, DeviceDescriptor, DeviceId,
    Result, Vendor,
};

/// OpenGL backend handle; zero-sized.
pub struct OpenGlBackend;
/// Process-wide OpenGL backend instance.
pub static OPENGL_BACKEND: OpenGlBackend = OpenGlBackend;

impl Backend for OpenGlBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::OpenGl
    }

    fn is_available(&self) -> bool {
        crate::drv::info()
            .map(|i| i.supports_compute)
            .unwrap_or(false)
    }

    fn enumerate(&self) -> Result<Vec<DeviceDescriptor>> {
        let Some(info) = crate::drv::info() else {
            return Ok(Vec::new());
        };
        if !info.supports_compute {
            return Ok(Vec::new());
        }
        let vendor = detect_vendor(&info.vendor);
        let tier = match vendor {
            Vendor::Nvidia | Vendor::Amd => ComputeTier::Consumer,
            Vendor::Intel | Vendor::Apple | Vendor::Qualcomm | Vendor::Arm | Vendor::Samsung => {
                ComputeTier::Mobile
            }
            _ => ComputeTier::Baseline,
        };
        Ok(vec![DeviceDescriptor {
            id: DeviceId {
                backend: BackendKind::OpenGl,
                ordinal: 0,
            },
            vendor,
            name: info.renderer,
            arch: format!("gl{}.{}", info.major, info.minor),
            total_memory_bytes: 0,
            multiprocessor_count: 0,
            clock_khz: 0,
            capability: Capability {
                flags: CapabilityFlags::FP32 | CapabilityFlags::FP16,
                tier,
                fp16_tflops: None,
                fp8_tflops: None,
                mem_bandwidth_gbs: None,
            },
        }])
    }

    fn capabilities(&self, device: u32) -> Result<CapabilityFlags> {
        // OpenGL exposes exactly one current context, at ordinal 0.
        if !self.enumerate()?.iter().any(|d| d.id.ordinal == device) {
            return Err(ironaccelerator_core::Error::InvalidArgument(
                "opengl exposes a single context at ordinal 0",
            ));
        }
        Ok(CapabilityFlags::FP32 | CapabilityFlags::FP16)
    }
}

/// Map a `GL_VENDOR` string to a [`Vendor`]. Mobile drivers report `ARM`
/// (Mali / Immortalis), `Qualcomm` (Adreno) and `Samsung Electronics …`
/// (Xclipse). The mobile vendors are matched first, and AMD only on whole
/// words, so a string such as "Imagination Technologies" is not taken for
/// ATI.
fn detect_vendor(s: &str) -> Vendor {
    let s = s.to_ascii_lowercase();
    let word = |w: &str| {
        s.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|t| t == w)
    };
    if s.contains("nvidia") {
        Vendor::Nvidia
    } else if s.contains("samsung") || s.contains("xclipse") {
        Vendor::Samsung
    } else if word("arm") || s.contains("mali") || s.contains("immortalis") {
        Vendor::Arm
    } else if s.contains("qualcomm") || s.contains("adreno") {
        Vendor::Qualcomm
    } else if word("amd")
        || word("ati")
        || s.contains("radeon")
        || s.contains("advanced micro devices")
    {
        Vendor::Amd
    } else if s.contains("intel") {
        Vendor::Intel
    } else if s.contains("apple") {
        Vendor::Apple
    } else {
        Vendor::Other
    }
}

#[cfg(test)]
mod vendor_tests {
    use super::*;

    #[test]
    fn gl_vendor_strings_map_to_vendors() {
        for (s, v) in [
            ("NVIDIA Corporation", Vendor::Nvidia),
            ("ATI Technologies Inc.", Vendor::Amd),
            ("AMD", Vendor::Amd),
            ("Intel", Vendor::Intel),
            ("Apple", Vendor::Apple),
            ("ARM", Vendor::Arm),
            ("Qualcomm", Vendor::Qualcomm),
            ("Samsung Electronics Co., Ltd.", Vendor::Samsung),
            ("Imagination Technologies", Vendor::Other),
            ("Mesa", Vendor::Other),
        ] {
            assert_eq!(detect_vendor(s), v, "{s}");
        }
    }
}
