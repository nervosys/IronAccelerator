//! Pins the hand-written Level Zero FFI values and struct layouts against
//! oneAPI Level Zero `include/ze_api.h` (github.com/oneapi-src/level-zero,
//! master @ 66c026e, `ZE_API_VERSION_CURRENT` 1.21, release line v1.36).
//!
//! No Intel GPU / NPU is available to exercise these bindings, so this is the
//! only check they get. Every number below was read from the header, not from
//! the crate.

use core::mem::{offset_of, size_of};
use ironaccelerator_levelzero::drv::*;

#[test]
fn ze_result_success() {
    assert_eq!(ZE_RESULT_SUCCESS, 0);
}

#[test]
fn ze_structure_type_values() {
    assert_eq!(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES, 0x3);
    assert_eq!(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES, 0x6);
    assert_eq!(ZE_STRUCTURE_TYPE_CONTEXT_DESC, 0xd);
    assert_eq!(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, 0xe);
    assert_eq!(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, 0xf);
    assert_eq!(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, 0x15);
    assert_eq!(ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, 0x16);
    assert_eq!(ZE_STRUCTURE_TYPE_MODULE_DESC, 0x1b);
    assert_eq!(ZE_STRUCTURE_TYPE_KERNEL_DESC, 0x1d);
}

#[test]
fn ze_device_type_values() {
    assert_eq!(ZE_DEVICE_TYPE_GPU, 1);
    assert_eq!(ZE_DEVICE_TYPE_CPU, 2);
    assert_eq!(ZE_DEVICE_TYPE_FPGA, 3);
    assert_eq!(ZE_DEVICE_TYPE_MCA, 4);
    assert_eq!(ZE_DEVICE_TYPE_VPU, 5);
}

#[test]
fn misc_enum_values() {
    assert_eq!(ZE_MODULE_FORMAT_IL_SPIRV, 0);
    assert_eq!(ZE_MODULE_FORMAT_NATIVE, 1);
    assert_eq!(ZE_COMMAND_QUEUE_MODE_DEFAULT, 0);
    assert_eq!(ZE_COMMAND_QUEUE_PRIORITY_NORMAL, 0);
    assert_eq!(ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE, 1);
    assert_eq!(ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY, 2);
    assert_eq!(ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COOPERATIVE_KERNELS, 4);
    assert_eq!(ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_METRICS, 8);
    assert_eq!(ZE_MAX_DEVICE_NAME, 256);
}

#[test]
fn small_struct_sizes() {
    assert_eq!(size_of::<ZeDeviceUuid>(), 16); // ZE_MAX_DEVICE_UUID_SIZE
    assert_eq!(size_of::<ZeGroupCount>(), 12);
    assert_eq!(offset_of!(ZeGroupCount, group_count_x), 0);
    assert_eq!(offset_of!(ZeGroupCount, group_count_y), 4);
    assert_eq!(offset_of!(ZeGroupCount, group_count_z), 8);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn ze_device_properties_layout() {
    type T = ZeDeviceProperties;
    assert_eq!(offset_of!(T, stype), 0);
    assert_eq!(offset_of!(T, p_next), 8);
    assert_eq!(offset_of!(T, type_), 16);
    assert_eq!(offset_of!(T, vendor_id), 20);
    assert_eq!(offset_of!(T, device_id), 24);
    assert_eq!(offset_of!(T, flags), 28);
    assert_eq!(offset_of!(T, subdevice_id), 32);
    assert_eq!(offset_of!(T, core_clock_rate), 36);
    assert_eq!(offset_of!(T, max_mem_alloc_size), 40);
    assert_eq!(offset_of!(T, max_hardware_contexts), 48);
    assert_eq!(offset_of!(T, max_command_queue_priority), 52);
    assert_eq!(offset_of!(T, num_threads_per_eu), 56);
    assert_eq!(offset_of!(T, physical_eu_simd_width), 60);
    assert_eq!(offset_of!(T, num_eus_per_subslice), 64);
    assert_eq!(offset_of!(T, num_subslices_per_slice), 68);
    assert_eq!(offset_of!(T, num_slices), 72);
    assert_eq!(offset_of!(T, timer_resolution), 80);
    assert_eq!(offset_of!(T, timestamp_valid_bits), 88);
    assert_eq!(offset_of!(T, kernel_timestamp_valid_bits), 92);
    assert_eq!(offset_of!(T, uuid), 96);
    assert_eq!(offset_of!(T, name), 112);
    assert_eq!(size_of::<T>(), 368);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn ze_desc_layouts() {
    assert_eq!(offset_of!(ZeContextDesc, flags), 16);
    assert_eq!(size_of::<ZeContextDesc>(), 24);

    assert_eq!(offset_of!(ZeCommandQueueDesc, ordinal), 16);
    assert_eq!(offset_of!(ZeCommandQueueDesc, index), 20);
    assert_eq!(offset_of!(ZeCommandQueueDesc, flags), 24);
    assert_eq!(offset_of!(ZeCommandQueueDesc, mode), 28);
    assert_eq!(offset_of!(ZeCommandQueueDesc, priority), 32);
    assert_eq!(size_of::<ZeCommandQueueDesc>(), 40);

    assert_eq!(
        offset_of!(ZeCommandListDesc, command_queue_group_ordinal),
        16
    );
    assert_eq!(offset_of!(ZeCommandListDesc, flags), 20);
    assert_eq!(size_of::<ZeCommandListDesc>(), 24);

    assert_eq!(offset_of!(ZeDeviceMemAllocDesc, flags), 16);
    assert_eq!(offset_of!(ZeDeviceMemAllocDesc, ordinal), 20);
    assert_eq!(size_of::<ZeDeviceMemAllocDesc>(), 24);

    assert_eq!(offset_of!(ZeHostMemAllocDesc, flags), 16);
    assert_eq!(size_of::<ZeHostMemAllocDesc>(), 24);

    assert_eq!(offset_of!(ZeModuleDesc, format), 16);
    assert_eq!(offset_of!(ZeModuleDesc, input_size), 24);
    assert_eq!(offset_of!(ZeModuleDesc, p_input_module), 32);
    assert_eq!(offset_of!(ZeModuleDesc, p_build_flags), 40);
    assert_eq!(offset_of!(ZeModuleDesc, p_constants), 48);
    assert_eq!(size_of::<ZeModuleDesc>(), 56);

    assert_eq!(offset_of!(ZeKernelDesc, flags), 16);
    assert_eq!(offset_of!(ZeKernelDesc, p_kernel_name), 24);
    assert_eq!(size_of::<ZeKernelDesc>(), 32);

    assert_eq!(offset_of!(ZeCommandQueueGroupProperties, stype), 0);
    assert_eq!(offset_of!(ZeCommandQueueGroupProperties, p_next), 8);
    assert_eq!(offset_of!(ZeCommandQueueGroupProperties, flags), 16);
    assert_eq!(
        offset_of!(ZeCommandQueueGroupProperties, max_memory_fill_pattern_size),
        24
    );
    assert_eq!(offset_of!(ZeCommandQueueGroupProperties, num_queues), 32);
    assert_eq!(size_of::<ZeCommandQueueGroupProperties>(), 40);
}

/// Public fn-pointer types against the `ze_api.h` prototypes, spelled with
/// plain types (`ze_*_handle_t` = pointer, `ze_result_t` = 32-bit enum).
#[test]
fn ze_signatures() {
    use core::ffi::c_void;
    type R = u32;
    type H = *mut c_void;
    let _: fn(ZeContextCreateFn) -> unsafe extern "C" fn(H, *const ZeContextDesc, *mut H) -> R =
        |f| f;
    let _: fn(ZeContextDestroyFn) -> unsafe extern "C" fn(H) -> R = |f| f;
    let _: fn(
        ZeCommandQueueCreateFn,
    ) -> unsafe extern "C" fn(H, H, *const ZeCommandQueueDesc, *mut H) -> R = |f| f;
    let _: fn(ZeCommandQueueDestroyFn) -> unsafe extern "C" fn(H) -> R = |f| f;
    let _: fn(
        ZeCommandListCreateFn,
    ) -> unsafe extern "C" fn(H, H, *const ZeCommandListDesc, *mut H) -> R = |f| f;
    let _: fn(ZeCommandListDestroyFn) -> unsafe extern "C" fn(H) -> R = |f| f;
    let _: fn(
        ZeMemAllocDeviceFn,
    ) -> unsafe extern "C" fn(
        H,
        *const ZeDeviceMemAllocDesc,
        usize,
        usize,
        H,
        *mut *mut c_void,
    ) -> R = |f| f;
    let _: fn(
        ZeMemAllocSharedFn,
    ) -> unsafe extern "C" fn(
        H,
        *const ZeDeviceMemAllocDesc,
        *const ZeHostMemAllocDesc,
        usize,
        usize,
        H,
        *mut *mut c_void,
    ) -> R = |f| f;
    let _: fn(ZeMemFreeFn) -> unsafe extern "C" fn(H, *mut c_void) -> R = |f| f;
    let _: fn(
        ZeModuleCreateFn,
    )
        -> unsafe extern "C" fn(H, H, *const ZeModuleDesc, *mut H, *mut *mut c_void) -> R = |f| f;
    let _: fn(ZeModuleDestroyFn) -> unsafe extern "C" fn(H) -> R = |f| f;
    let _: fn(ZeKernelCreateFn) -> unsafe extern "C" fn(H, *const ZeKernelDesc, *mut H) -> R =
        |f| f;
    let _: fn(ZeKernelDestroyFn) -> unsafe extern "C" fn(H) -> R = |f| f;
    let _: fn(ZeKernelSetGroupSizeFn) -> unsafe extern "C" fn(H, u32, u32, u32) -> R = |f| f;
    let _: fn(
        ZeKernelSetArgumentValueFn,
    ) -> unsafe extern "C" fn(H, u32, usize, *const c_void) -> R = |f| f;
    let _: fn(
        ZeCommandListAppendLaunchKernelFn,
    ) -> unsafe extern "C" fn(H, H, *const ZeGroupCount, H, u32, *mut H) -> R = |f| f;
    let _: fn(
        ZeCommandListAppendMemoryCopyFn,
    )
        -> unsafe extern "C" fn(H, *mut c_void, *const c_void, usize, H, u32, *mut H) -> R = |f| f;
    let _: fn(ZeCommandListCloseFn) -> unsafe extern "C" fn(H) -> R = |f| f;
    let _: fn(ZeCommandListResetFn) -> unsafe extern "C" fn(H) -> R = |f| f;
    let _: fn(
        ZeCommandQueueExecuteCommandListsFn,
    ) -> unsafe extern "C" fn(H, u32, *const H, H) -> R = |f| f;
    let _: fn(ZeCommandQueueSynchronizeFn) -> unsafe extern "C" fn(H, u64) -> R = |f| f;
    let _: fn(
        ZeDeviceGetCommandQueueGroupPropertiesFn,
    ) -> unsafe extern "C" fn(H, *mut u32, *mut ZeCommandQueueGroupProperties) -> R = |f| f;
}
