//! Pins hand-written FFI values to the ROCm headers.
//!
//! Checked against `hip_runtime_api.h` / `library_types.h` / `hiprtc.h`
//! (HIP, ROCm/rocm-systems), `hipblas-common.h` and `hipblaslt.h`
//! (ROCm/rocm-libraries), and RCCL `nccl.h.in`. Several of these were once
//! CUDA's numbers copied over; HIP numbers its enums independently, so a
//! wrong tag asks the library for a different attribute or decodes its
//! answer as the wrong error.

use iron_rocm_sys::hip::{HipDeviceAttribute as A, HipResult};
use iron_rocm_sys::hipblas::{HipblasDataType, HipblasStatus};
use iron_rocm_sys::hipblaslt::{
    HipblasComputeType as C, HipblasLtEpilogue, HipblasLtMatmulAlgo, HipblasLtMatmulDescAttr as D,
    HipblasLtMatmulHeuristicResult, HipblasLtMatmulPreferenceAttr, HipblasLtMatrixLayoutAttr as L,
    HipblasLtOrder, HipblasPointerMode,
};
use iron_rocm_sys::hiprtc::HiprtcResult;
use iron_rocm_sys::miopen::{
    MiopenActivationMode, MiopenConvolutionMode, MiopenDataType, MiopenStatus,
};
use iron_rocm_sys::rccl::{RcclDataType, RcclRedOp, RcclResult, RcclUniqueId};

#[test]
fn hip_device_attributes() {
    let cases = [
        (A::ClockRate, 5),
        (A::ConcurrentKernels, 8),
        (A::IntegratedDevice, 16),
        (A::L2CacheSize, 19),
        (A::ComputeCapabilityMajor, 23),
        (A::ManagedMemory, 24),
        (A::MaxBlockDimX, 26),
        (A::MaxBlockDimY, 27),
        (A::MaxBlockDimZ, 28),
        (A::MaxGridDimX, 29),
        (A::MaxGridDimY, 30),
        (A::MaxGridDimZ, 31),
        (A::MaxThreadsPerBlock, 56),
        (A::MaxThreadsPerMultiProcessor, 57),
        (A::MemoryBusWidth, 59),
        (A::MemoryClockRate, 60),
        (A::ComputeCapabilityMinor, 61),
        (A::MultiprocessorCount, 63),
        (A::PciBusId, 67),
        (A::PciDeviceId, 68),
        (A::MaxRegistersPerBlock, 71),
        (A::MaxSharedMemoryPerBlock, 74),
        (A::WarpSize, 87),
    ];
    for (attr, v) in cases {
        assert_eq!(attr as i32, v, "{attr:?}");
    }
}

#[test]
fn hip_result_codes() {
    assert_eq!(HipResult::from_raw(700), HipResult::ErrorIllegalAddress);
    assert_eq!(HipResult::from_raw(719), HipResult::ErrorLaunchFailure);
    assert_eq!(HipResult::from_raw(999), HipResult::ErrorUnknown);
}

#[test]
fn hipblas_status_codes() {
    let names = [
        "Success",
        "NotInitialized",
        "AllocFailed",
        "InvalidValue",
        "MappingError",
        "ExecutionFailed",
        "InternalError",
        "NotSupported",
        "ArchMismatch",
        "HandleIsNullptr",
        "InvalidEnum",
        "Unknown",
    ];
    for (raw, name) in names.iter().enumerate() {
        assert_eq!(HipblasStatus::from_raw(raw as u32).name(), Some(*name));
    }
}

#[test]
fn hip_data_types() {
    assert_eq!(HipblasDataType::R32F as u32, 0);
    assert_eq!(HipblasDataType::R16F as u32, 2);
    assert_eq!(HipblasDataType::R16BF as u32, 14);
    assert_eq!(HipblasDataType::R8F_E4M3 as u32, 28);
    assert_eq!(HipblasDataType::R8F_E4M3_FNUZ as u32, 1000);
    assert_eq!(HipblasDataType::R8F_E5M2_FNUZ as u32, 1001);
}

#[test]
fn hipblas_compute_types() {
    assert_eq!(C::F16 as u32, 0);
    assert_eq!(C::F32 as u32, 2);
    assert_eq!(C::F32FastF16 as u32, 4);
    assert_eq!(C::F32FastBF16 as u32, 5);
    assert_eq!(C::F32FastTF32 as u32, 6);
    assert_eq!(C::F64 as u32, 7);
    assert_eq!(C::I32 as u32, 9);
    assert_eq!(C::F32Fast8fFnuz as u32, 100);
}

/// `hipblasGemmEx` takes `hipblasComputeType_t` for its compute type, not
/// `hipDataType`. Before 3.2.2 it was bound as `hipDataType`, so `R32F` (0)
/// arrived as `HIPBLAS_COMPUTE_16F` (0).
#[test]
fn hipblas_gemm_ex_signature() {
    use iron_rocm_sys::hipblas::{HipblasComputeType, HipblasFns, HipblasHandle, HipblasOp};
    use std::ffi::{c_int, c_void};
    type GemmEx = unsafe extern "C" fn(
        HipblasHandle,
        HipblasOp,
        HipblasOp,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        HipblasDataType,
        c_int,
        *const c_void,
        HipblasDataType,
        c_int,
        *const c_void,
        *mut c_void,
        HipblasDataType,
        c_int,
        HipblasComputeType,
        u32,
    ) -> HipblasStatus;
    fn field(f: &HipblasFns) -> GemmEx {
        f.hipblasGemmEx
    }
    let _ = field;
    assert_eq!(iron_rocm_sys::hipblas::HIPBLAS_GEMM_DEFAULT, 160);
    assert_eq!(HipblasDataType::R32I as u32, 10);
}

#[test]
fn hipblaslt_attributes() {
    assert_eq!(D::BiasPointer as u32, 3);
    assert_eq!(D::BiasDataType as u32, 4);
    assert_eq!(D::ScaleA as u32, 5);
    assert_eq!(D::ScaleD as u32, 8);
    assert_eq!(D::PointerMode as u32, 13);
    assert_eq!(D::AmaxD as u32, 14);
    assert_eq!(L::BatchCount as u32, 0);
    assert_eq!(L::StridedBatchOffset as u32, 1);
    assert_eq!(L::Type as u32, 2);
    assert_eq!(L::Order as u32, 3);
    assert_eq!(L::Ld as u32, 6);
    assert_eq!(HipblasLtMatmulPreferenceAttr::MaxWorkspaceBytes as u32, 1);
    assert_eq!(HipblasLtEpilogue::GeluBias as u32, 36);
    assert_eq!(HipblasLtOrder::Col as u32, 0);
    assert_eq!(HipblasLtOrder::Row as u32, 1);
    assert_eq!(HipblasPointerMode::Host as u32, 0);
    assert_eq!(HipblasPointerMode::Device as u32, 1);
}

/// `hipblasLtMatmulHeuristicResult_t` arrays are written by the library; a
/// wrong element size misreads every result after the first.
#[test]
fn hipblaslt_struct_layout() {
    use std::mem::{offset_of, size_of};
    assert_eq!(size_of::<HipblasLtMatmulAlgo>(), 24);
    assert_eq!(size_of::<HipblasLtMatmulHeuristicResult>(), 56);
    assert_eq!(
        offset_of!(HipblasLtMatmulHeuristicResult, workspace_size),
        24
    );
    assert_eq!(offset_of!(HipblasLtMatmulHeuristicResult, state), 32);
    assert_eq!(offset_of!(HipblasLtMatmulHeuristicResult, waves_count), 36);
    assert_eq!(offset_of!(HipblasLtMatmulHeuristicResult, reserved), 40);
}

#[test]
fn hiprtc_and_rccl() {
    assert_eq!(HiprtcResult::from_raw(100), HiprtcResult::Linking);
    assert_eq!(RcclResult::from_raw(7), RcclResult::InProgress);
    assert_eq!(RcclDataType::BF16 as u32, 9);
    assert_eq!(RcclDataType::F8E5M2 as u32, 11);
    assert_eq!(RcclRedOp::Avg as u32, 4);
    assert_eq!(std::mem::size_of::<RcclUniqueId>(), 128);
}

#[test]
fn miopen_values() {
    let status_names = [
        "Success",
        "NotInitialized",
        "InvalidValue",
        "BadParm",
        "AllocFailed",
        "InternalError",
        "NotImplemented",
        "UnknownError",
        "UnsupportedOp",
        "RedirectToHip",
        "VersionMismatch",
    ];
    for (raw, name) in status_names.iter().enumerate() {
        assert_eq!(MiopenStatus::from_raw(raw as u32).name(), Some(*name));
    }
    assert_eq!(MiopenDataType::Half as u32, 0);
    assert_eq!(MiopenDataType::Float as u32, 1);
    assert_eq!(MiopenDataType::Int32 as u32, 2);
    assert_eq!(MiopenDataType::Int8 as u32, 3);
    assert_eq!(MiopenDataType::BFloat16 as u32, 5);
    assert_eq!(MiopenDataType::Double as u32, 6);
    assert_eq!(MiopenDataType::Float8Fnuz as u32, 7);
    assert_eq!(MiopenDataType::BFloat8Fnuz as u32, 8);
    assert_eq!(MiopenDataType::Int64 as u32, 9);
    assert_eq!(MiopenConvolutionMode::Convolution as u32, 0);
    assert_eq!(MiopenConvolutionMode::Depthwise as u32, 3);
    assert_eq!(MiopenActivationMode::Relu as u32, 3);
    assert_eq!(MiopenActivationMode::Clamp as u32, 10);
}
