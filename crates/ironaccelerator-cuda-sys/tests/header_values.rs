//! Pins hand-written FFI values that once disagreed with the vendor headers.
//!
//! Every value here was checked against the shipping header (CUDA 13.3
//! `cuda.h` / `library_types.h` / `cusparse.h` / `cupti_result.h`, cuDNN 9.27
//! `cudnn_graph.h`, cuTENSOR 2.8 `cutensor/types.h`). A wrong tag is not a
//! cosmetic bug: it sends the library a different request, or decodes its
//! answer as the wrong error.

use iron_cuda_sys::cublas_lt::CudaDataType;
use iron_cuda_sys::cudnn::{self, CudnnStatus};
use iron_cuda_sys::cupti::CuptiResult;
use iron_cuda_sys::cusparse::CusparseOrder;
use iron_cuda_sys::cutensor::{CutensorStatus, CutensorWorksizePref};
use iron_cuda_sys::driver::CUresult;

#[test]
fn cuda_result_codes() {
    assert_eq!(CUresult::IllegalAddress.raw(), 700);
    assert_eq!(CUresult::LaunchFailed.raw(), 719);
    assert_eq!(CUresult::from_raw(700), CUresult::IllegalAddress);
    assert_eq!(CUresult::from_raw(719), CUresult::LaunchFailed);
}

#[test]
fn narrow_float_data_types() {
    assert_eq!(CudaDataType::R8F_E4M3 as u32, 28);
    assert_eq!(CudaDataType::R8F_UE4M3 as u32, 28, "alias of R8F_E4M3");
    assert_eq!(CudaDataType::R8F_UE8M0 as u32, 30);
    assert_eq!(CudaDataType::R6F_E2M3 as u32, 31);
    assert_eq!(CudaDataType::R6F_E3M2 as u32, 32);
    assert_eq!(CudaDataType::R4F_E2M1 as u32, 33);
}

#[test]
fn sparse_order() {
    assert_eq!(CusparseOrder::Col as u32, 1);
    assert_eq!(CusparseOrder::Row as u32, 2);
}

#[test]
fn cupti_result_codes() {
    assert_eq!(CuptiResult::from_raw(13), CuptiResult::NotReady);
    assert_eq!(CuptiResult::from_raw(14), CuptiResult::NotCompatible);
    assert_eq!(CuptiResult::from_raw(15), CuptiResult::NotInitialized);
    assert_eq!(CuptiResult::from_raw(27), CuptiResult::NotSupported);
    assert_eq!(CuptiResult::from_raw(10).name(), None);
}

#[test]
fn cudnn9_status_codes() {
    assert_eq!(CudnnStatus::from_raw(0), CudnnStatus::Success);
    assert_eq!(CudnnStatus::from_raw(1001), CudnnStatus::NotInitialized);
    assert_eq!(CudnnStatus::from_raw(2000), CudnnStatus::BadParam);
    assert_eq!(CudnnStatus::from_raw(3000), CudnnStatus::NotSupported);
    assert_eq!(CudnnStatus::from_raw(3007), CudnnStatus::ArchMismatch);
    assert_eq!(CudnnStatus::from_raw(4000), CudnnStatus::InternalError);
    assert_eq!(CudnnStatus::from_raw(5000), CudnnStatus::ExecutionFailed);
    assert_eq!(CudnnStatus::from_raw(9).name(), None);
}

#[test]
fn cudnn9_backend_attribute_ids() {
    assert_eq!(cudnn::CUDNN_ATTR_EXECUTION_PLAN_HANDLE, 400);
    assert_eq!(cudnn::CUDNN_ATTR_OPERATIONGRAPH_HANDLE, 800);
    assert_eq!(cudnn::CUDNN_ATTR_OPERATIONGRAPH_OPS, 801);
    assert_eq!(cudnn::CUDNN_ATTR_TENSOR_DIMENSIONS, 902);
    assert_eq!(cudnn::CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, 1001);
    assert_eq!(cudnn::CUDNN_ATTR_ENGINE_OPERATION_GRAPH, 1300);
    assert_eq!(cudnn::CUDNN_ATTR_OPERATION_MATMUL_ADESC, 1520);
    assert_eq!(cudnn::CUDNN_POINTWISE_SUB, 9);
    assert_eq!(cudnn::CUDNN_POINTWISE_CMP_GE, 303);
}

#[test]
fn cutensor2_values() {
    assert_eq!(CutensorWorksizePref::MinWorkspace as u32, 1);
    assert_eq!(CutensorWorksizePref::Recommended as u32, 2);
    assert_eq!(CutensorWorksizePref::Max as u32, 3);
    assert_eq!(
        CutensorStatus::from_raw(19),
        CutensorStatus::InsufficientWorkspace
    );
}

/// The point of the newtype codes: any value a library returns is
/// representable — no undefined behaviour, no information lost.
#[test]
fn unknown_codes_round_trip() {
    for raw in [1u32, 46, 222, 999, 12345, u32::MAX] {
        let r = CUresult::from_raw(raw);
        assert_eq!(r.raw(), raw);
    }
    let unknown = CUresult::from_raw(12345);
    assert_eq!(unknown.name(), None);
    assert_eq!(format!("{unknown:?}"), "CUresult(12345)");
    assert_eq!(
        format!("{:?}", CUresult::IllegalAddress),
        "CUresult::IllegalAddress"
    );
    assert_eq!(std::mem::size_of::<CUresult>(), 4);
}

// ── IPC / shareable handles / dma-buf / UVM / P2P / persisting L2 ──────────
// Values from CUDA 13.5 `cuda.h`.

mod interop {
    use iron_cuda_sys::driver::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn new_result_codes() {
        assert_eq!(CUresult::UnsupportedLimit.raw(), 215);
        assert_eq!(CUresult::PeerAccessUnsupported.raw(), 217);
        assert_eq!(CUresult::PeerAccessNotEnabled.raw(), 705);
        assert_eq!(CUresult::NotPermitted.raw(), 800);
        assert_eq!(CUresult::NotSupported.raw(), 801);
    }

    #[test]
    fn ipc_handles() {
        assert_eq!(CU_IPC_HANDLE_SIZE, 64);
        assert_eq!(size_of::<CUipcMemHandle>(), 64);
        assert_eq!(size_of::<CUipcEventHandle>(), 64);
        assert_eq!(size_of::<CUmemFabricHandle>(), 64);
        assert_eq!(CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS, 0x1);
    }

    #[test]
    fn attach_and_device_sentinels() {
        assert_eq!(CU_MEM_ATTACH_GLOBAL, 0x1);
        assert_eq!(CU_MEM_ATTACH_HOST, 0x2);
        assert_eq!(CU_MEM_ATTACH_SINGLE, 0x4);
        assert_eq!(CU_DEVICE_CPU, -1);
        assert_eq!(CU_DEVICE_INVALID, -2);
    }

    #[test]
    fn mem_handle_and_location() {
        assert_eq!(CUmemAllocationHandleType::None as u32, 0x0);
        assert_eq!(CUmemAllocationHandleType::PosixFileDescriptor as u32, 0x1);
        assert_eq!(CUmemAllocationHandleType::Win32 as u32, 0x2);
        assert_eq!(CUmemAllocationHandleType::Win32Kmt as u32, 0x4);
        assert_eq!(CUmemAllocationHandleType::Fabric as u32, 0x8);
        assert_eq!(CUmemLocationType::Device as u32, 0x1);
        assert_eq!(CUmemLocationType::Host as u32, 0x2);
        assert_eq!(CUmemLocationType::HostNuma as u32, 0x3);
        assert_eq!(CUmemLocationType::HostNumaCurrent as u32, 0x4);
        assert_eq!(size_of::<CUmemLocation>(), 8);
        assert_eq!(offset_of!(CUmemLocation, id), 4);
        assert_eq!(size_of::<CUmemAllocationProp>(), 32);
        assert_eq!(offset_of!(CUmemAllocationProp, win32_handle_metadata), 16);
        assert_eq!(offset_of!(CUmemAllocationProp, alloc_flags), 24);
        assert_eq!(CU_MEM_ACCESS_FLAGS_PROT_NONE, 0x0);
        assert_eq!(CU_MEM_ACCESS_FLAGS_PROT_READ, 0x1);
        assert_eq!(CU_MEM_ACCESS_FLAGS_PROT_READWRITE, 0x3);
        assert_eq!(CU_MEM_CREATE_USAGE_TILE_POOL, 0x1);
        assert_eq!(CU_MEM_CREATE_USAGE_HW_DECOMPRESS, 0x2);
        assert_eq!(CU_MEM_CREATE_USAGE_GPU_DIRECT_RDMA_OVER_PCIE, 0x4);
    }

    #[test]
    fn dma_buf_and_rdma() {
        assert_eq!(CUmemRangeHandleType::DmaBufFd as u32, 0x1);
        assert_eq!(CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE, 0x1);
        assert_eq!(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST, 1);
        assert_eq!(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_MEMOPS, 2);
        assert_eq!(CUGPUDirectRDMAWritesOrdering::None.raw(), 0);
        assert_eq!(CUGPUDirectRDMAWritesOrdering::Owner.raw(), 100);
        assert_eq!(CUGPUDirectRDMAWritesOrdering::AllDevices.raw(), 200);
        assert_eq!(CUflushGPUDirectRDMAWritesScope::ToOwner as u32, 100);
        assert_eq!(CUflushGPUDirectRDMAWritesScope::ToAllDevices as u32, 200);
        assert_eq!(CUflushGPUDirectRDMAWritesTarget::CurrentCtx as u32, 0);
    }

    #[test]
    fn pointer_attributes() {
        use CUpointer_attribute as P;
        let expect = [
            (P::Context, 1),
            (P::MemoryType, 2),
            (P::DevicePointer, 3),
            (P::HostPointer, 4),
            (P::P2pTokens, 5),
            (P::SyncMemops, 6),
            (P::BufferId, 7),
            (P::IsManaged, 8),
            (P::DeviceOrdinal, 9),
            (P::IsLegacyCudaIpcCapable, 10),
            (P::RangeStartAddr, 11),
            (P::RangeSize, 12),
            (P::Mapped, 13),
            (P::AllowedHandleTypes, 14),
            (P::IsGpuDirectRdmaCapable, 15),
            (P::AccessFlags, 16),
            (P::MempoolHandle, 17),
            (P::MappingSize, 18),
            (P::MappingBaseAddr, 19),
            (P::MemoryBlockId, 20),
            (P::IsHwDecompressCapable, 21),
            (P::LocalityDomainOrdinal, 22),
        ];
        for (a, v) in expect {
            assert_eq!(a as u32, v, "{a:?}");
        }
        assert_eq!(CUmemorytype::Host.raw(), 1);
        assert_eq!(CUmemorytype::Device.raw(), 2);
        assert_eq!(CUmemorytype::Array.raw(), 3);
        assert_eq!(CUmemorytype::Unified.raw(), 4);
    }

    #[test]
    fn device_attributes() {
        use CUdevice_attribute as A;
        let expect = [
            (A::PciBusId, 33),
            (A::PciDeviceId, 34),
            (A::L2CacheSize, 38),
            (A::PciDomainId, 50),
            (A::ManagedMemory, 83),
            (A::HostNativeAtomicSupported, 86),
            (A::PageableMemoryAccess, 88),
            (A::ConcurrentManagedAccess, 89),
            (A::CanUseHostPointerForRegisteredMem, 91),
            (A::DirectManagedMemAccessFromHost, 101),
            (A::VirtualMemoryManagementSupported, 102),
            (A::HandleTypePosixFileDescriptorSupported, 103),
            (A::HandleTypeWin32HandleSupported, 104),
            (A::HandleTypeWin32KmtHandleSupported, 105),
            (A::MaxPersistingL2CacheSize, 108),
            (A::MaxAccessPolicyWindowSize, 109),
            (A::GpuDirectRdmaWithCudaVmmSupported, 110),
            (A::MemoryPoolsSupported, 115),
            (A::GpuDirectRdmaSupported, 116),
            (A::GpuDirectRdmaFlushWritesOptions, 117),
            (A::GpuDirectRdmaWritesOrdering, 118),
            (A::MempoolSupportedHandleTypes, 119),
            (A::DmaBufSupported, 124),
            (A::IpcEventSupported, 125),
            (A::HandleTypeFabricSupported, 128),
            (A::MulticastSupported, 132),
            (A::MpsEnabled, 133),
        ];
        for (a, v) in expect {
            assert_eq!(a as i32, v, "{a:?}");
        }
    }

    #[test]
    fn p2p_attributes() {
        use CUdevice_P2PAttribute as P;
        assert_eq!(P::PerformanceRank as u32, 0x01);
        assert_eq!(P::AccessSupported as u32, 0x02);
        assert_eq!(P::NativeAtomicSupported as u32, 0x03);
        assert_eq!(P::CudaArrayAccessSupported as u32, 0x04);
        assert_eq!(P::OnlyPartialNativeAtomicSupported as u32, 0x05);
    }

    #[test]
    fn managed_memory_enums() {
        use CUmem_advise as A;
        assert_eq!(A::SetReadMostly as u32, 1);
        assert_eq!(A::UnsetReadMostly as u32, 2);
        assert_eq!(A::SetPreferredLocation as u32, 3);
        assert_eq!(A::UnsetPreferredLocation as u32, 4);
        assert_eq!(A::SetAccessedBy as u32, 5);
        assert_eq!(A::UnsetAccessedBy as u32, 6);
        use CUmem_range_attribute as R;
        assert_eq!(R::ReadMostly as u32, 1);
        assert_eq!(R::PreferredLocation as u32, 2);
        assert_eq!(R::AccessedBy as u32, 3);
        assert_eq!(R::LastPrefetchLocation as u32, 4);
        assert_eq!(R::PreferredLocationType as u32, 5);
        assert_eq!(R::PreferredLocationId as u32, 6);
        assert_eq!(R::LastPrefetchLocationType as u32, 7);
        assert_eq!(R::LastPrefetchLocationId as u32, 8);
    }

    #[test]
    fn limits() {
        use CUlimit as L;
        assert_eq!(L::StackSize as u32, 0x00);
        assert_eq!(L::PrintfFifoSize as u32, 0x01);
        assert_eq!(L::MallocHeapSize as u32, 0x02);
        assert_eq!(L::DevRuntimeSyncDepth as u32, 0x03);
        assert_eq!(L::DevRuntimePendingLaunchCount as u32, 0x04);
        assert_eq!(L::MaxL2FetchGranularity as u32, 0x05);
        assert_eq!(L::PersistingL2CacheSize as u32, 0x06);
        assert_eq!(L::ShmemSize as u32, 0x07);
        assert_eq!(L::CigEnabled as u32, 0x08);
        assert_eq!(L::CigShmemFallbackEnabled as u32, 0x09);
        assert_eq!(L::PerBlockMemorySize as u32, 0x0A);
    }

    #[test]
    fn access_policy_and_stream_attributes() {
        assert_eq!(CUaccessProperty::Normal.raw(), 0);
        assert_eq!(CUaccessProperty::Streaming.raw(), 1);
        assert_eq!(CUaccessProperty::Persisting.raw(), 2);
        assert_eq!(size_of::<CUaccessPolicyWindow>(), 32);
        assert_eq!(offset_of!(CUaccessPolicyWindow, num_bytes), 8);
        assert_eq!(offset_of!(CUaccessPolicyWindow, hitRatio), 16);
        assert_eq!(offset_of!(CUaccessPolicyWindow, hitProp), 20);
        assert_eq!(offset_of!(CUaccessPolicyWindow, missProp), 24);

        assert_eq!(CUstreamAttrID::AccessPolicyWindow as u32, 1);
        assert_eq!(CUstreamAttrID::SynchronizationPolicy as u32, 3);
        assert_eq!(CUstreamAttrID::Priority as u32, 8);
        assert_eq!(CUstreamAttrID::MemSyncDomainMap as u32, 9);
        assert_eq!(CUstreamAttrID::MemSyncDomain as u32, 10);
        assert_eq!(CUsynchronizationPolicy::Auto.raw(), 1);
        assert_eq!(CUsynchronizationPolicy::Spin.raw(), 2);
        assert_eq!(CUsynchronizationPolicy::Yield.raw(), 3);
        assert_eq!(CUsynchronizationPolicy::BlockingSync.raw(), 4);
        assert_eq!(size_of::<CUlaunchMemSyncDomainMap>(), 2);

        // `CUlaunchAttributeValue_union` is `char pad[64]` plus pointer-bearing
        // members, so 64 bytes, 8-aligned.
        assert_eq!(size_of::<CUstreamAttrValue>(), 64);
        assert_eq!(align_of::<CUstreamAttrValue>(), 8);
    }
}
