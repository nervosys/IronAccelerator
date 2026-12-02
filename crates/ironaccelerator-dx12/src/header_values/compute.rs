//! Header-derived pins for the hand-written FFI in [`crate::compute`].
//!
//! Same sources and counting rules as `header_values/drv.rs`: `d3d12.h` and
//! `d3dcommon.h` from microsoft/DirectX-Headers (main, `D3D12_SDK_VERSION`
//! 620), `dxgiformat.h` from the same repo. Slot numbers are positions in the
//! header's C `*Vtbl` struct, one per `DECLSPEC_XFGVIRT` marker, including
//! every inherited `IUnknown` / `ID3D12Object` / `ID3D12DeviceChild` /
//! `ID3D12Pageable` / `ID3D12CommandList` slot.

use super::*;
use crate::drv::header_values::assert_guid;
use core::mem::{align_of, offset_of, size_of};

const P: usize = size_of::<usize>();

macro_rules! slot {
    ($vtbl:ty, $field:ident) => {
        offset_of!($vtbl, $field) / P
    };
}

#[test]
fn enum_values_match_d3d12_h() {
    // D3D12_COMMAND_LIST_TYPE: DIRECT 0, BUNDLE 1, COMPUTE 2, ...
    assert_eq!(COMMAND_LIST_TYPE_COMPUTE, 2);
    // D3D12_HEAP_TYPE: DEFAULT 1, UPLOAD 2, READBACK 3.
    assert_eq!(HEAP_TYPE_DEFAULT, 1);
    assert_eq!(HEAP_TYPE_UPLOAD, 2);
    assert_eq!(HEAP_TYPE_READBACK, 3);
    // D3D12_RESOURCE_DIMENSION_BUFFER 1; D3D12_TEXTURE_LAYOUT_ROW_MAJOR 1.
    assert_eq!(RESOURCE_DIMENSION_BUFFER, 1);
    assert_eq!(TEXTURE_LAYOUT_ROW_MAJOR, 1);
    // dxgiformat.h DXGI_FORMAT_UNKNOWN 0.
    assert_eq!(DXGI_FORMAT_UNKNOWN, 0);
    // D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS 0x4.
    assert_eq!(RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 0x4);
    // D3D12_RESOURCE_STATES.
    assert_eq!(RESOURCE_STATE_COMMON, 0);
    assert_eq!(RESOURCE_STATE_UNORDERED_ACCESS, 0x8);
    assert_eq!(RESOURCE_STATE_COPY_DEST, 0x400);
    assert_eq!(RESOURCE_STATE_COPY_SOURCE, 0x800);
    // GENERIC_READ = 0x1 | 0x2 | 0x40 | 0x80 | 0x200 | 0x800, spelled out as
    // the header does.
    assert_eq!(
        RESOURCE_STATE_GENERIC_READ,
        0x1 | 0x2 | 0x40 | 0x80 | 0x200 | 0x800
    );
    // D3D12_RESOURCE_BARRIER_TYPE: TRANSITION 0 (ALIASING, UAV follow by +1).
    assert_eq!(RESOURCE_BARRIER_TYPE_TRANSITION, 0);
    // `#define D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES ( 0xffffffff )`.
    assert_eq!(RESOURCE_BARRIER_ALL_SUBRESOURCES, 0xffff_ffff);
    // D3D12_ROOT_PARAMETER_TYPE: DESCRIPTOR_TABLE 0, then each member is the
    // previous + 1: 32BIT_CONSTANTS 1, CBV 2, SRV 3, UAV 4.
    assert_eq!(ROOT_PARAMETER_TYPE_UAV, 4);
    // D3D12_SHADER_VISIBILITY_ALL 0.
    assert_eq!(SHADER_VISIBILITY_ALL, 0);
    // D3D_ROOT_SIGNATURE_VERSION_1 0x1 (== _1_0; _1_1 is 0x2).
    assert_eq!(ROOT_SIGNATURE_VERSION_1, 1);
    // D3D12_DESCRIPTOR_HEAP_TYPE: CBV_SRV_UAV 0, SAMPLER 1, RTV 2, DSV 3.
    assert_eq!(DescriptorHeapType::CbvSrvUav as u32, 0);
    assert_eq!(DescriptorHeapType::Sampler as u32, 1);
    assert_eq!(DescriptorHeapType::Rtv as u32, 2);
    assert_eq!(DescriptorHeapType::Dsv as u32, 3);
    assert_eq!(DESCRIPTOR_HEAP_FLAG_NONE, 0);
    assert_eq!(DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 1);
}

#[test]
fn iids_match_midl_interface() {
    assert_guid(
        "IID_ID3D12CommandQueue",
        &IID_ID3D12_COMMAND_QUEUE,
        "0ec870a6-5d7e-4c22-8cfc-5baae07616ed",
    );
    assert_guid(
        "IID_ID3D12CommandAllocator",
        &IID_ID3D12_COMMAND_ALLOCATOR,
        "6102dee4-af59-4b09-b999-b44d73f09b24",
    );
    assert_guid(
        "IID_ID3D12GraphicsCommandList",
        &IID_ID3D12_GRAPHICS_COMMAND_LIST,
        "5b160d0f-ac1b-4185-8ba8-b3ae42a5a455",
    );
    assert_guid(
        "IID_ID3D12Fence",
        &IID_ID3D12_FENCE,
        "0a753dcf-c4d8-4b91-adf6-be5a60d95a76",
    );
    assert_guid(
        "IID_ID3D12Resource",
        &IID_ID3D12_RESOURCE,
        "696442be-a72e-4059-bc79-5b5c98040fad",
    );
    assert_guid(
        "IID_ID3D12RootSignature",
        &IID_ID3D12_ROOT_SIGNATURE,
        "c54a6b66-72df-4ee8-8be5-a946a1429214",
    );
    assert_guid(
        "IID_ID3D12PipelineState",
        &IID_ID3D12_PIPELINE_STATE,
        "765a30f3-f624-4c6f-a828-ace948622445",
    );
    assert_guid(
        "IID_ID3D12DescriptorHeap",
        &IID_ID3D12_DESCRIPTOR_HEAP,
        "8efb471d-616c-4f49-90f7-127bb763fa51",
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn struct_layouts_match_d3d12_h_x64() {
    // D3D12_RANGE { SIZE_T Begin; SIZE_T End; }
    assert_eq!(offset_of!(Range, begin), 0);
    assert_eq!(offset_of!(Range, end), 8);
    assert_eq!(size_of::<Range>(), 16);

    // D3D12_RESOURCE_BARRIER { Type; Flags; union { TRANSITION { ID3D12Resource*;
    // UINT Subresource; StateBefore; StateAfter } (24 after padding);
    // ALIASING (16); UAV (8) } } — union is 24 bytes, 8-aligned, at offset 8.
    assert_eq!(offset_of!(ResourceBarrier, type_), 0);
    assert_eq!(offset_of!(ResourceBarrier, flags), 4);
    assert_eq!(offset_of!(ResourceBarrier, resource), 8);
    assert_eq!(offset_of!(ResourceBarrier, subresource), 16);
    assert_eq!(offset_of!(ResourceBarrier, state_before), 20);
    assert_eq!(offset_of!(ResourceBarrier, state_after), 24);
    assert_eq!(size_of::<ResourceBarrier>(), 32);
    assert_eq!(align_of::<ResourceBarrier>(), 8);

    // D3D12_ROOT_PARAMETER { ParameterType; union { DESCRIPTOR_TABLE { UINT;
    // const RANGE* } (16); CONSTANTS (12); DESCRIPTOR { UINT ShaderRegister;
    // UINT RegisterSpace } (8) }; ShaderVisibility; }
    assert_eq!(offset_of!(RootParameterUav, parameter_type), 0);
    assert_eq!(offset_of!(RootParameterUav, shader_register), 8);
    assert_eq!(offset_of!(RootParameterUav, register_space), 12);
    assert_eq!(offset_of!(RootParameterUav, shader_visibility), 24);
    assert_eq!(size_of::<RootParameterUav>(), 32);
    assert_eq!(align_of::<RootParameterUav>(), 8);

    // D3D12_ROOT_SIGNATURE_DESC { UINT NumParameters; const ROOT_PARAMETER*;
    // UINT NumStaticSamplers; const STATIC_SAMPLER_DESC*; Flags; }
    assert_eq!(offset_of!(RootSignatureDesc, num_parameters), 0);
    assert_eq!(offset_of!(RootSignatureDesc, p_parameters), 8);
    assert_eq!(offset_of!(RootSignatureDesc, num_static_samplers), 16);
    assert_eq!(offset_of!(RootSignatureDesc, p_static_samplers), 24);
    assert_eq!(offset_of!(RootSignatureDesc, flags), 32);
    assert_eq!(size_of::<RootSignatureDesc>(), 40);

    // D3D12_COMPUTE_PIPELINE_STATE_DESC { ID3D12RootSignature*; SHADER_BYTECODE
    // CS { const void*; SIZE_T }; UINT NodeMask; CACHED_PIPELINE_STATE
    // { const void*; SIZE_T }; Flags; }
    assert_eq!(offset_of!(ComputePipelineStateDesc, root_signature), 0);
    assert_eq!(offset_of!(ComputePipelineStateDesc, cs_bytecode), 8);
    assert_eq!(offset_of!(ComputePipelineStateDesc, cs_length), 16);
    assert_eq!(offset_of!(ComputePipelineStateDesc, node_mask), 24);
    assert_eq!(offset_of!(ComputePipelineStateDesc, cached_blob), 32);
    assert_eq!(offset_of!(ComputePipelineStateDesc, cached_size), 40);
    assert_eq!(offset_of!(ComputePipelineStateDesc, flags), 48);
    assert_eq!(size_of::<ComputePipelineStateDesc>(), 56);

    // D3D12_COMMAND_QUEUE_DESC { Type; INT Priority; Flags; UINT NodeMask; }
    assert_eq!(offset_of!(CommandQueueDesc, type_), 0);
    assert_eq!(offset_of!(CommandQueueDesc, priority), 4);
    assert_eq!(offset_of!(CommandQueueDesc, flags), 8);
    assert_eq!(offset_of!(CommandQueueDesc, node_mask), 12);
    assert_eq!(size_of::<CommandQueueDesc>(), 16);
}

#[test]
fn vtable_slots_match_d3d12_h() {
    // ID3D12CommandQueueVtbl (19 slots): GetDevice 7, UpdateTileMappings 8,
    // CopyTileMappings 9, ExecuteCommandLists 10, SetMarker 11, BeginEvent 12,
    // EndEvent 13, Signal 14, Wait 15.
    assert_eq!(slot!(ICommandQueueVtbl, execute_command_lists), 10);
    assert_eq!(slot!(ICommandQueueVtbl, signal), 14);
    assert_eq!(size_of::<ICommandQueueVtbl>(), 16 * P);

    // ID3D12CommandAllocatorVtbl (9 slots): Reset 8.
    assert_eq!(slot!(ICommandAllocatorVtbl, reset), 8);
    assert_eq!(size_of::<ICommandAllocatorVtbl>(), 9 * P);

    // ID3D12GraphicsCommandListVtbl (60 slots): ID3D12CommandList::GetType 8,
    // Close 9, Reset 10, Dispatch 14, CopyBufferRegion 15, SetPipelineState 25,
    // ResourceBarrier 26, SetComputeRootSignature 29,
    // SetComputeRootUnorderedAccessView 41.
    assert_eq!(slot!(IGraphicsCommandListVtbl, close), 9);
    assert_eq!(slot!(IGraphicsCommandListVtbl, reset), 10);
    assert_eq!(slot!(IGraphicsCommandListVtbl, dispatch), 14);
    assert_eq!(slot!(IGraphicsCommandListVtbl, copy_buffer_region), 15);
    assert_eq!(slot!(IGraphicsCommandListVtbl, set_pipeline_state), 25);
    assert_eq!(slot!(IGraphicsCommandListVtbl, resource_barrier), 26);
    assert_eq!(slot!(IGraphicsCommandListVtbl, set_descriptor_heaps), 28);
    assert_eq!(
        slot!(IGraphicsCommandListVtbl, set_compute_root_signature),
        29
    );
    assert_eq!(
        slot!(IGraphicsCommandListVtbl, set_compute_root_descriptor_table),
        31
    );
    assert_eq!(
        slot!(
            IGraphicsCommandListVtbl,
            set_compute_root_unordered_access_view
        ),
        41
    );
    assert_eq!(size_of::<IGraphicsCommandListVtbl>(), 42 * P);

    // ID3D12FenceVtbl (11 slots): GetCompletedValue 8.
    assert_eq!(slot!(IFenceVtbl, get_completed_value), 8);
    assert_eq!(size_of::<IFenceVtbl>(), 9 * P);

    // ID3D12ResourceVtbl (15 slots): Map 8, Unmap 9, GetDesc 10,
    // GetGPUVirtualAddress 11.
    assert_eq!(slot!(IResourceVtbl, map), 8);
    assert_eq!(slot!(IResourceVtbl, unmap), 9);
    assert_eq!(slot!(IResourceVtbl, get_gpu_virtual_address), 11);
    assert_eq!(size_of::<IResourceVtbl>(), 12 * P);

    // d3dcommon.h ID3D10BlobVtbl (ID3DBlob): GetBufferPointer 3, GetBufferSize 4.
    assert_eq!(slot!(IBlobVtbl, get_buffer_pointer), 3);
    assert_eq!(slot!(IBlobVtbl, get_buffer_size), 4);
    assert_eq!(size_of::<IBlobVtbl>(), 5 * P);

    // d3d12.h ID3D12DescriptorHeapVtbl (11 slots): GetDesc 8,
    // GetCPUDescriptorHandleForHeapStart 9, GetGPUDescriptorHandleForHeapStart 10.
    assert_eq!(
        slot!(
            IDescriptorHeapVtbl,
            get_cpu_descriptor_handle_for_heap_start
        ),
        9
    );
    assert_eq!(
        slot!(
            IDescriptorHeapVtbl,
            get_gpu_descriptor_handle_for_heap_start
        ),
        10
    );
    assert_eq!(size_of::<IDescriptorHeapVtbl>(), 11 * P);
}
