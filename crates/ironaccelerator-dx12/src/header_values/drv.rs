//! Header-derived pins for the hand-written FFI in [`crate::drv`].
//!
//! Every expected number below was read out of Microsoft's headers, not
//! recalled: `d3d12.h` / `d3dcommon.h` from microsoft/DirectX-Headers (main,
//! `D3D12_SDK_VERSION` 620) and `dxgi.h` / `winerror.h` / `winnt.h` from the
//! Windows SDK 10.0.28000.0. Vtable slot numbers are positions in the header's
//! C `*Vtbl` struct, counted one per `DECLSPEC_XFGVIRT` marker (the header's
//! `#if !defined(_WIN32)` / `#else` pairs for struct-returning methods are two
//! spellings of one slot). Struct offsets are the x64 layout of the header's
//! field list.
//!
//! These are child modules of the FFI modules so they can see private items
//! without widening their visibility.

use super::*;
use core::mem::{align_of, offset_of, size_of};

/// Size of one vtable slot / pointer.
const P: usize = size_of::<usize>();

/// Parse the registry form of a GUID, as it appears in `MIDL_INTERFACE("...")`.
fn guid(s: &str) -> Guid {
    let p: Vec<&str> = s.split('-').collect();
    assert_eq!(p.len(), 5, "malformed GUID literal {s}");
    let tail = format!("{}{}", p[3], p[4]);
    let mut data4 = [0u8; 8];
    for (i, b) in data4.iter_mut().enumerate() {
        *b = u8::from_str_radix(&tail[2 * i..2 * i + 2], 16).unwrap();
    }
    Guid {
        data1: u32::from_str_radix(p[0], 16).unwrap(),
        data2: u16::from_str_radix(p[1], 16).unwrap(),
        data3: u16::from_str_radix(p[2], 16).unwrap(),
        data4,
    }
}

pub(crate) fn assert_guid(name: &str, got: &Guid, header: &str) {
    let want = guid(header);
    assert!(
        got.data1 == want.data1
            && got.data2 == want.data2
            && got.data3 == want.data3
            && got.data4 == want.data4,
        "{name} does not match the header's {header}"
    );
}

#[test]
fn hresults_and_flags_match_headers() {
    // winerror.h: `#define S_OK ((HRESULT)0L)`.
    assert_eq!(S_OK, 0);
    // winerror.h: `#define DXGI_ERROR_NOT_FOUND _HRESULT_TYPEDEF_(0x887A0002L)`.
    assert_eq!(DXGI_ERROR_NOT_FOUND as u32, 0x887A_0002);
    // dxgi.h DXGI_ADAPTER_FLAG: NONE 0, REMOTE 1, SOFTWARE 2.
    assert_eq!(DXGI_ADAPTER_FLAG_SOFTWARE, 2);
    // d3d12.h D3D12_SHADER_MIN_PRECISION_SUPPORT: 10_BIT 0x1, 16_BIT 0x2.
    assert_eq!(MIN_PRECISION_16_BIT, 0x2);
}

#[test]
fn feature_selectors_match_d3d12_h() {
    // d3d12.h enum D3D12_FEATURE — every member has an explicit initialiser.
    assert_eq!(D3D12_FEATURE_D3D12_OPTIONS, 0);
    assert_eq!(D3D12_FEATURE_FEATURE_LEVELS, 2);
    assert_eq!(D3D12_FEATURE_D3D12_OPTIONS1, 8);
    assert_eq!(D3D12_FEATURE_ARCHITECTURE1, 16);
    assert_eq!(D3D12_FEATURE_D3D12_OPTIONS4, 23);
}

#[test]
fn feature_levels_match_d3dcommon_h() {
    // d3dcommon.h enum D3D_FEATURE_LEVEL.
    assert_eq!(D3D_FEATURE_LEVEL_11_0, 0xb000);
    assert_eq!(D3D_FEATURE_LEVEL_11_1, 0xb100);
    assert_eq!(D3D_FEATURE_LEVEL_12_0, 0xc000);
    assert_eq!(D3D_FEATURE_LEVEL_12_1, 0xc100);
    assert_eq!(D3D_FEATURE_LEVEL_12_2, 0xc200);
}

#[test]
fn iids_match_midl_interface() {
    assert_guid(
        "IID_IDXGIFactory1",
        &IID_IDXGI_FACTORY1,
        "770aae78-f26f-4dba-a829-253c83d1b387",
    );
    assert_guid(
        "IID_ID3D12Device",
        &IID_ID3D12_DEVICE,
        "189819f1-1db6-4b57-be54-1821339b85f7",
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn struct_layouts_match_headers_x64() {
    // guiddef.h GUID { unsigned long; unsigned short; unsigned short; unsigned char[8]; }
    assert_eq!(size_of::<Guid>(), 16);
    assert_eq!(offset_of!(Guid, data4), 8);

    // winnt.h LUID { DWORD LowPart; LONG HighPart; }
    assert_eq!(size_of::<Luid>(), 8);
    assert_eq!(offset_of!(Luid, high_part), 4);

    // dxgi.h DXGI_ADAPTER_DESC1 { WCHAR Description[128]; UINT VendorId, DeviceId,
    // SubSysId, Revision; SIZE_T DedicatedVideoMemory, DedicatedSystemMemory,
    // SharedSystemMemory; LUID AdapterLuid; UINT Flags; }
    assert_eq!(offset_of!(DxgiAdapterDesc1, description), 0);
    assert_eq!(offset_of!(DxgiAdapterDesc1, vendor_id), 256);
    assert_eq!(offset_of!(DxgiAdapterDesc1, device_id), 260);
    assert_eq!(offset_of!(DxgiAdapterDesc1, sub_sys_id), 264);
    assert_eq!(offset_of!(DxgiAdapterDesc1, revision), 268);
    assert_eq!(offset_of!(DxgiAdapterDesc1, dedicated_video_memory), 272);
    assert_eq!(offset_of!(DxgiAdapterDesc1, dedicated_system_memory), 280);
    assert_eq!(offset_of!(DxgiAdapterDesc1, shared_system_memory), 288);
    assert_eq!(offset_of!(DxgiAdapterDesc1, adapter_luid), 296);
    assert_eq!(offset_of!(DxgiAdapterDesc1, flags), 304);
    assert_eq!(size_of::<DxgiAdapterDesc1>(), 312);

    // d3d12.h D3D12_DESCRIPTOR_HEAP_DESC { Type; UINT NumDescriptors; Flags; UINT NodeMask; }
    assert_eq!(offset_of!(DescriptorHeapDesc, type_), 0);
    assert_eq!(offset_of!(DescriptorHeapDesc, num_descriptors), 4);
    assert_eq!(offset_of!(DescriptorHeapDesc, flags), 8);
    assert_eq!(offset_of!(DescriptorHeapDesc, node_mask), 12);
    assert_eq!(size_of::<DescriptorHeapDesc>(), 16);

    // d3d12.h D3D12_HEAP_PROPERTIES: three enums + two UINTs.
    assert_eq!(offset_of!(HeapProperties, type_), 0);
    assert_eq!(offset_of!(HeapProperties, cpu_page_property), 4);
    assert_eq!(offset_of!(HeapProperties, memory_pool_preference), 8);
    assert_eq!(offset_of!(HeapProperties, creation_node_mask), 12);
    assert_eq!(offset_of!(HeapProperties, visible_node_mask), 16);
    assert_eq!(size_of::<HeapProperties>(), 20);

    // d3d12.h D3D12_RESOURCE_DESC { Dimension; UINT64 Alignment; UINT64 Width;
    // UINT Height; UINT16 DepthOrArraySize; UINT16 MipLevels; DXGI_FORMAT Format;
    // DXGI_SAMPLE_DESC SampleDesc {UINT Count; UINT Quality}; Layout; Flags; }
    assert_eq!(offset_of!(ResourceDesc, dimension), 0);
    assert_eq!(offset_of!(ResourceDesc, alignment), 8);
    assert_eq!(offset_of!(ResourceDesc, width), 16);
    assert_eq!(offset_of!(ResourceDesc, height), 24);
    assert_eq!(offset_of!(ResourceDesc, depth_or_array_size), 28);
    assert_eq!(offset_of!(ResourceDesc, mip_levels), 30);
    assert_eq!(offset_of!(ResourceDesc, format), 32);
    assert_eq!(offset_of!(ResourceDesc, sample_count), 36);
    assert_eq!(offset_of!(ResourceDesc, sample_quality), 40);
    assert_eq!(offset_of!(ResourceDesc, layout), 44);
    assert_eq!(offset_of!(ResourceDesc, flags), 48);
    assert_eq!(size_of::<ResourceDesc>(), 56);
    assert_eq!(align_of::<ResourceDesc>(), 8);

    // D3D12_FEATURE_DATA_FEATURE_LEVELS { UINT; const D3D_FEATURE_LEVEL*; D3D_FEATURE_LEVEL; }
    assert_eq!(offset_of!(FeatureDataFeatureLevels, num_feature_levels), 0);
    assert_eq!(
        offset_of!(FeatureDataFeatureLevels, p_feature_levels_requested),
        8
    );
    assert_eq!(
        offset_of!(FeatureDataFeatureLevels, max_supported_feature_level),
        16
    );
    assert_eq!(size_of::<FeatureDataFeatureLevels>(), 24);

    // D3D12_FEATURE_DATA_D3D12_OPTIONS: 15 four-byte members (BOOL/enum/UINT).
    assert_eq!(
        offset_of!(FeatureDataOptions, double_precision_float_shader_ops),
        0
    );
    assert_eq!(offset_of!(FeatureDataOptions, min_precision_support), 8);
    assert_eq!(
        offset_of!(
            FeatureDataOptions,
            max_gpu_virtual_address_bits_per_resource
        ),
        36
    );
    assert_eq!(offset_of!(FeatureDataOptions, resource_heap_tier), 56);
    assert_eq!(size_of::<FeatureDataOptions>(), 60);

    // D3D12_FEATURE_DATA_D3D12_OPTIONS1 { BOOL WaveOps; UINT Min, Max, Total;
    // BOOL ExpandedComputeResourceStates; BOOL Int64ShaderOps; }
    assert_eq!(offset_of!(FeatureDataOptions1, wave_ops), 0);
    assert_eq!(offset_of!(FeatureDataOptions1, wave_lane_count_min), 4);
    assert_eq!(offset_of!(FeatureDataOptions1, wave_lane_count_max), 8);
    assert_eq!(offset_of!(FeatureDataOptions1, total_lane_count), 12);
    assert_eq!(
        offset_of!(FeatureDataOptions1, expanded_compute_resource_states),
        16
    );
    assert_eq!(offset_of!(FeatureDataOptions1, int64_shader_ops), 20);
    assert_eq!(size_of::<FeatureDataOptions1>(), 24);

    // D3D12_FEATURE_DATA_D3D12_OPTIONS4 { BOOL; enum; BOOL Native16BitShaderOpsSupported; }
    assert_eq!(
        offset_of!(FeatureDataOptions4, native_16bit_shader_ops_supported),
        8
    );
    assert_eq!(size_of::<FeatureDataOptions4>(), 12);

    // D3D12_FEATURE_DATA_ARCHITECTURE1 { UINT NodeIndex; BOOL TileBasedRenderer;
    // BOOL UMA; BOOL CacheCoherentUMA; BOOL IsolatedMMU; }
    assert_eq!(offset_of!(FeatureDataArchitecture1, node_index), 0);
    assert_eq!(offset_of!(FeatureDataArchitecture1, uma), 8);
    assert_eq!(offset_of!(FeatureDataArchitecture1, isolated_mmu), 16);
    assert_eq!(size_of::<FeatureDataArchitecture1>(), 20);
}

/// Slot index of a vtable field.
macro_rules! slot {
    ($vtbl:ty, $field:ident) => {
        offset_of!($vtbl, $field) / P
    };
}

#[test]
fn vtable_slots_match_headers() {
    // IUnknownVtbl: QueryInterface 0, AddRef 1, Release 2.
    assert_eq!(slot!(IUnknownVtbl, query_interface), 0);
    assert_eq!(slot!(IUnknownVtbl, add_ref), 1);
    assert_eq!(slot!(IUnknownVtbl, release), 2);
    assert_eq!(size_of::<IUnknownVtbl>(), 3 * P);

    // dxgi.h IDXGIFactory1Vtbl (14 slots): ... IDXGIFactory::CreateSoftwareAdapter 11,
    // IDXGIFactory1::EnumAdapters1 12, IDXGIFactory1::IsCurrent 13.
    assert_eq!(slot!(IDxgiFactory1Vtbl, enum_adapters1), 12);
    assert_eq!(size_of::<IDxgiFactory1Vtbl>(), 14 * P);

    // dxgi.h IDXGIAdapter1Vtbl (11 slots): IDXGIAdapter1::GetDesc1 10.
    assert_eq!(slot!(IDxgiAdapter1Vtbl, get_desc1), 10);
    assert_eq!(size_of::<IDxgiAdapter1Vtbl>(), 11 * P);

    // d3d12.h ID3D12DeviceVtbl (44 slots; declared here through CreateFence).
    assert_eq!(slot!(ID3d12DeviceVtbl, create_command_queue), 8);
    assert_eq!(slot!(ID3d12DeviceVtbl, create_command_allocator), 9);
    assert_eq!(slot!(ID3d12DeviceVtbl, create_compute_pipeline_state), 11);
    assert_eq!(slot!(ID3d12DeviceVtbl, create_command_list), 12);
    assert_eq!(slot!(ID3d12DeviceVtbl, check_feature_support), 13);
    assert_eq!(slot!(ID3d12DeviceVtbl, create_descriptor_heap), 14);
    assert_eq!(
        slot!(ID3d12DeviceVtbl, get_descriptor_handle_increment_size),
        15
    );
    assert_eq!(slot!(ID3d12DeviceVtbl, create_root_signature), 16);
    assert_eq!(slot!(ID3d12DeviceVtbl, create_committed_resource), 27);
    assert_eq!(slot!(ID3d12DeviceVtbl, create_fence), 36);
    assert_eq!(size_of::<ID3d12DeviceVtbl>(), 37 * P);
}
