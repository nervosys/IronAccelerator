//! Minimal `ze_loader` driver: `zeInit`, driver walk, device walk,
//! `zeDeviceGetProperties`. Enough for the planner; kernel launch lives
//! in higher layers.
//!
//! `drop(sym)` on a `libloading::Symbol` is intentional — it releases the
//! borrow on the Library so the next `lib.get(...)` can proceed. Symbol is
//! `Copy` and doesn't impl `Drop`, but the borrow lives in its lifetime
//! parameter, which `drop` does end. We silence the spurious lint module-wide.
//!
//! Everything is loaded via `libloading` so the crate compiles on hosts
//! without Level Zero installed; the backend simply reports unavailable.

#![allow(clippy::drop_non_drop)] // see module docs above

use core::ffi::c_void;
use libloading::{Library, Symbol};
use once_cell::sync::OnceCell;

// ── Raw FFI types ──────────────────────────────────────────────────────────

/// Mirrors `ze_result_t`; `0` is success.
pub type ZeResult = u32;
/// `ZE_RESULT_SUCCESS` value of `ze_result_t`.
pub const ZE_RESULT_SUCCESS: ZeResult = 0;

/// `ze_driver_handle_t`.
pub type ZeDriverHandle = *mut c_void;
/// `ze_device_handle_t`.
pub type ZeDeviceHandle = *mut c_void;

/// `ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES` value of `ze_structure_type_t`, for `ze_device_properties_t::stype`.
///
/// The header marks this deprecated since 1.17 in favour of
/// `ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2`; the only difference is the unit
/// of `timerResolution` (nanoseconds here, cycles/s with `_1_2`), which this
/// crate does not read.
pub const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x3;

/// `ZE_DEVICE_TYPE_GPU` value of `ze_device_type_t`: integrated or discrete GPU.
pub const ZE_DEVICE_TYPE_GPU: u32 = 1;
/// `ZE_DEVICE_TYPE_CPU` value of `ze_device_type_t`: CPU device.
pub const ZE_DEVICE_TYPE_CPU: u32 = 2;
/// `ZE_DEVICE_TYPE_FPGA` value of `ze_device_type_t`: FPGA device.
pub const ZE_DEVICE_TYPE_FPGA: u32 = 3;
/// `ZE_DEVICE_TYPE_MCA` value of `ze_device_type_t`: memory copy accelerator.
pub const ZE_DEVICE_TYPE_MCA: u32 = 4;
/// `ZE_DEVICE_TYPE_VPU` value of `ze_device_type_t`: vision processing unit (NPU).
pub const ZE_DEVICE_TYPE_VPU: u32 = 5;

/// Length of `ze_device_properties_t::name` in bytes.
pub const ZE_MAX_DEVICE_NAME: usize = 256;

/// Mirrors `ze_device_uuid_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZeDeviceUuid {
    /// Raw 16-byte UUID.
    pub id: [u8; 16],
}

/// Mirrors `ze_device_properties_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZeDeviceProperties {
    /// `ze_device_properties_t::stype`.
    pub stype: u32,
    /// `ze_device_properties_t::pNext`.
    pub p_next: *mut c_void,
    /// `ze_device_properties_t::type`, one of the `ZE_DEVICE_TYPE_*` values.
    pub type_: u32,
    /// `ze_device_properties_t::vendorId`: PCI vendor ID.
    pub vendor_id: u32,
    /// `ze_device_properties_t::deviceId`: PCI device ID.
    pub device_id: u32,
    /// `ze_device_properties_t::flags`: `ze_device_property_flags_t`
    /// (`ZE_DEVICE_PROPERTY_FLAG_*` bits).
    pub flags: u32,
    /// `ze_device_properties_t::subdeviceId`.
    pub subdevice_id: u32,
    /// `ze_device_properties_t::coreClockRate`, in MHz.
    pub core_clock_rate: u32,
    /// `ze_device_properties_t::maxMemAllocSize`, in bytes.
    pub max_mem_alloc_size: u64,
    /// `ze_device_properties_t::maxHardwareContexts`.
    pub max_hardware_contexts: u32,
    /// `ze_device_properties_t::maxCommandQueuePriority`.
    pub max_command_queue_priority: u32,
    /// `ze_device_properties_t::numThreadsPerEU`.
    pub num_threads_per_eu: u32,
    /// `ze_device_properties_t::physicalEUSimdWidth`.
    pub physical_eu_simd_width: u32,
    /// `ze_device_properties_t::numEUsPerSubslice`.
    pub num_eus_per_subslice: u32,
    /// `ze_device_properties_t::numSubslicesPerSlice`.
    pub num_subslices_per_slice: u32,
    /// `ze_device_properties_t::numSlices`.
    pub num_slices: u32,
    /// `ze_device_properties_t::timerResolution`.
    pub timer_resolution: u64,
    /// `ze_device_properties_t::timestampValidBits`.
    pub timestamp_valid_bits: u32,
    /// `ze_device_properties_t::kernelTimestampValidBits`.
    pub kernel_timestamp_valid_bits: u32,
    /// `ze_device_properties_t::uuid`.
    pub uuid: ZeDeviceUuid,
    /// `ze_device_properties_t::name`: NUL-terminated device name.
    pub name: [core::ffi::c_char; ZE_MAX_DEVICE_NAME],
}

/// `ze_context_handle_t`.
pub type ZeContextHandle = *mut c_void;
/// `ze_command_queue_handle_t`.
pub type ZeCommandQueueHandle = *mut c_void;
/// `ze_command_list_handle_t`.
pub type ZeCommandListHandle = *mut c_void;

/// `ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES` value of `ze_structure_type_t`.
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES: u32 = 0x6;
/// `ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE` bit in `ze_command_queue_group_properties_t::flags`.
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE: u32 = 1 << 0;
/// `ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY` bit in `ze_command_queue_group_properties_t::flags`.
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY: u32 = 1 << 1;
/// `ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COOPERATIVE_KERNELS` bit.
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COOPERATIVE_KERNELS: u32 = 1 << 2;
/// `ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_METRICS` bit.
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_METRICS: u32 = 1 << 3;

/// Mirrors `ze_command_queue_group_properties_t` (`ze_api.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZeCommandQueueGroupProperties {
    /// `ze_command_queue_group_properties_t::stype`.
    pub stype: u32,
    /// `ze_command_queue_group_properties_t::pNext`.
    pub p_next: *mut c_void,
    /// `ze_command_queue_group_properties_t::flags` (`ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_*`).
    pub flags: u32,
    /// `ze_command_queue_group_properties_t::maxMemoryFillPatternSize`.
    pub max_memory_fill_pattern_size: usize,
    /// `ze_command_queue_group_properties_t::numQueues`.
    pub num_queues: u32,
}

/// `ZE_STRUCTURE_TYPE_CONTEXT_DESC` value of `ze_structure_type_t`.
pub const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xd;
/// `ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC` value of `ze_structure_type_t`.
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0xe;
/// `ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC` value of `ze_structure_type_t`.
pub const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: u32 = 0xf;
/// `ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC` value of `ze_structure_type_t`.
pub const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
/// `ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC` value of `ze_structure_type_t`.
pub const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;
/// `ZE_STRUCTURE_TYPE_MODULE_DESC` value of `ze_structure_type_t`.
pub const ZE_STRUCTURE_TYPE_MODULE_DESC: u32 = 0x1b;
/// `ZE_STRUCTURE_TYPE_KERNEL_DESC` value of `ze_structure_type_t`.
pub const ZE_STRUCTURE_TYPE_KERNEL_DESC: u32 = 0x1d;

/// `ZE_MODULE_FORMAT_IL_SPIRV` value of `ze_module_format_t`: SPIR-V input.
pub const ZE_MODULE_FORMAT_IL_SPIRV: u32 = 0;
/// `ZE_MODULE_FORMAT_NATIVE` value of `ze_module_format_t`: device-native binary.
pub const ZE_MODULE_FORMAT_NATIVE: u32 = 1;

/// `ze_module_handle_t`.
pub type ZeModuleHandle = *mut c_void;
/// `ze_kernel_handle_t`.
pub type ZeKernelHandle = *mut c_void;

/// Mirrors `ze_device_mem_alloc_desc_t`.
#[repr(C)]
pub struct ZeDeviceMemAllocDesc {
    /// `ze_device_mem_alloc_desc_t::stype`.
    pub stype: u32,
    /// `ze_device_mem_alloc_desc_t::pNext`.
    pub p_next: *const c_void,
    /// `ze_device_mem_alloc_desc_t::flags`.
    pub flags: u32,
    /// `ze_device_mem_alloc_desc_t::ordinal`: device memory ordinal to allocate from.
    pub ordinal: u32,
}

/// Mirrors `ze_host_mem_alloc_desc_t`.
#[repr(C)]
pub struct ZeHostMemAllocDesc {
    /// `ze_host_mem_alloc_desc_t::stype`.
    pub stype: u32,
    /// `ze_host_mem_alloc_desc_t::pNext`.
    pub p_next: *const c_void,
    /// `ze_host_mem_alloc_desc_t::flags`.
    pub flags: u32,
}

/// Mirrors `ze_module_desc_t`.
#[repr(C)]
pub struct ZeModuleDesc {
    /// `ze_module_desc_t::stype`.
    pub stype: u32,
    /// `ze_module_desc_t::pNext`.
    pub p_next: *const c_void,
    /// `ze_module_desc_t::format`, one of the `ZE_MODULE_FORMAT_*` values.
    pub format: u32,
    /// `ze_module_desc_t::inputSize`, in bytes.
    pub input_size: usize,
    /// `ze_module_desc_t::pInputModule`.
    pub p_input_module: *const u8,
    /// `ze_module_desc_t::pBuildFlags`.
    pub p_build_flags: *const core::ffi::c_char,
    /// `ze_module_desc_t::pConstants`.
    pub p_constants: *const c_void,
}

/// Mirrors `ze_kernel_desc_t`.
#[repr(C)]
pub struct ZeKernelDesc {
    /// `ze_kernel_desc_t::stype`.
    pub stype: u32,
    /// `ze_kernel_desc_t::pNext`.
    pub p_next: *const c_void,
    /// `ze_kernel_desc_t::flags`.
    pub flags: u32,
    /// `ze_kernel_desc_t::pKernelName`.
    pub p_kernel_name: *const core::ffi::c_char,
}

/// Mirrors `ze_group_count_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZeGroupCount {
    /// `ze_group_count_t::groupCountX`.
    pub group_count_x: u32,
    /// `ze_group_count_t::groupCountY`.
    pub group_count_y: u32,
    /// `ze_group_count_t::groupCountZ`.
    pub group_count_z: u32,
}

/// `ZE_COMMAND_QUEUE_MODE_DEFAULT` value for `ze_command_queue_desc_t::mode`.
pub const ZE_COMMAND_QUEUE_MODE_DEFAULT: u32 = 0;
/// `ZE_COMMAND_QUEUE_PRIORITY_NORMAL` value for `ze_command_queue_desc_t::priority`.
pub const ZE_COMMAND_QUEUE_PRIORITY_NORMAL: u32 = 0;

/// Mirrors `ze_context_desc_t`.
#[repr(C)]
pub struct ZeContextDesc {
    /// `ze_context_desc_t::stype`.
    pub stype: u32,
    /// `ze_context_desc_t::pNext`.
    pub p_next: *const c_void,
    /// `ze_context_desc_t::flags`.
    pub flags: u32,
}

/// Mirrors `ze_command_queue_desc_t`.
#[repr(C)]
pub struct ZeCommandQueueDesc {
    /// `ze_command_queue_desc_t::stype`.
    pub stype: u32,
    /// `ze_command_queue_desc_t::pNext`.
    pub p_next: *const c_void,
    /// `ze_command_queue_desc_t::ordinal`: command queue group ordinal.
    pub ordinal: u32,
    /// `ze_command_queue_desc_t::index`: queue index within the group.
    pub index: u32,
    /// `ze_command_queue_desc_t::flags`.
    pub flags: u32,
    /// `ze_command_queue_desc_t::mode`.
    pub mode: u32,
    /// `ze_command_queue_desc_t::priority`.
    pub priority: u32,
}

/// Mirrors `ze_command_list_desc_t`.
#[repr(C)]
pub struct ZeCommandListDesc {
    /// `ze_command_list_desc_t::stype`.
    pub stype: u32,
    /// `ze_command_list_desc_t::pNext`.
    pub p_next: *const c_void,
    /// `ze_command_list_desc_t::commandQueueGroupOrdinal`.
    pub command_queue_group_ordinal: u32,
    /// `ze_command_list_desc_t::flags`.
    pub flags: u32,
}

type ZeInitFn = unsafe extern "C" fn(flags: u32) -> ZeResult;
/// Function-pointer type of `zeContextCreate`.
pub type ZeContextCreateFn = unsafe extern "C" fn(
    h_driver: ZeDriverHandle,
    desc: *const ZeContextDesc,
    ph_context: *mut ZeContextHandle,
) -> ZeResult;
/// Function-pointer type of `zeContextDestroy`.
pub type ZeContextDestroyFn = unsafe extern "C" fn(h_context: ZeContextHandle) -> ZeResult;
/// Function-pointer type of `zeCommandQueueCreate`.
pub type ZeCommandQueueCreateFn = unsafe extern "C" fn(
    h_context: ZeContextHandle,
    h_device: ZeDeviceHandle,
    desc: *const ZeCommandQueueDesc,
    ph_queue: *mut ZeCommandQueueHandle,
) -> ZeResult;
/// Function-pointer type of `zeCommandQueueDestroy`.
pub type ZeCommandQueueDestroyFn = unsafe extern "C" fn(h_queue: ZeCommandQueueHandle) -> ZeResult;
/// Function-pointer type of `zeCommandListCreate`.
pub type ZeCommandListCreateFn = unsafe extern "C" fn(
    h_context: ZeContextHandle,
    h_device: ZeDeviceHandle,
    desc: *const ZeCommandListDesc,
    ph_list: *mut ZeCommandListHandle,
) -> ZeResult;
/// Function-pointer type of `zeCommandListDestroy`.
pub type ZeCommandListDestroyFn = unsafe extern "C" fn(h_list: ZeCommandListHandle) -> ZeResult;
type ZeDriverGetFn =
    unsafe extern "C" fn(p_count: *mut u32, ph_drivers: *mut ZeDriverHandle) -> ZeResult;
type ZeDeviceGetFn = unsafe extern "C" fn(
    h_driver: ZeDriverHandle,
    p_count: *mut u32,
    ph_devices: *mut ZeDeviceHandle,
) -> ZeResult;
type ZeDeviceGetPropertiesFn = unsafe extern "C" fn(
    h_device: ZeDeviceHandle,
    p_properties: *mut ZeDeviceProperties,
) -> ZeResult;
/// Function-pointer type of `zeDeviceGetCommandQueueGroupProperties`.
pub type ZeDeviceGetCommandQueueGroupPropertiesFn = unsafe extern "C" fn(
    h_device: ZeDeviceHandle,
    p_count: *mut u32,
    p_launch_queue_group_properties: *mut ZeCommandQueueGroupProperties,
) -> ZeResult;

/// Function-pointer type of `zeMemAllocDevice`.
pub type ZeMemAllocDeviceFn = unsafe extern "C" fn(
    h_context: ZeContextHandle,
    device_desc: *const ZeDeviceMemAllocDesc,
    size: usize,
    alignment: usize,
    h_device: ZeDeviceHandle,
    pptr: *mut *mut c_void,
) -> ZeResult;
/// Function-pointer type of `zeMemAllocShared`.
pub type ZeMemAllocSharedFn = unsafe extern "C" fn(
    h_context: ZeContextHandle,
    device_desc: *const ZeDeviceMemAllocDesc,
    host_desc: *const ZeHostMemAllocDesc,
    size: usize,
    alignment: usize,
    h_device: ZeDeviceHandle,
    pptr: *mut *mut c_void,
) -> ZeResult;
/// Function-pointer type of `zeMemFree`.
pub type ZeMemFreeFn =
    unsafe extern "C" fn(h_context: ZeContextHandle, ptr: *mut c_void) -> ZeResult;
/// Function-pointer type of `zeModuleCreate`.
pub type ZeModuleCreateFn = unsafe extern "C" fn(
    h_context: ZeContextHandle,
    h_device: ZeDeviceHandle,
    desc: *const ZeModuleDesc,
    ph_module: *mut ZeModuleHandle,
    ph_build_log: *mut *mut c_void,
) -> ZeResult;
/// Function-pointer type of `zeModuleDestroy`.
pub type ZeModuleDestroyFn = unsafe extern "C" fn(h_module: ZeModuleHandle) -> ZeResult;
/// Function-pointer type of `zeKernelCreate`.
pub type ZeKernelCreateFn = unsafe extern "C" fn(
    h_module: ZeModuleHandle,
    desc: *const ZeKernelDesc,
    ph_kernel: *mut ZeKernelHandle,
) -> ZeResult;
/// Function-pointer type of `zeKernelDestroy`.
pub type ZeKernelDestroyFn = unsafe extern "C" fn(h_kernel: ZeKernelHandle) -> ZeResult;
/// Function-pointer type of `zeKernelSetGroupSize`.
pub type ZeKernelSetGroupSizeFn =
    unsafe extern "C" fn(h_kernel: ZeKernelHandle, gx: u32, gy: u32, gz: u32) -> ZeResult;
/// Function-pointer type of `zeKernelSetArgumentValue`.
pub type ZeKernelSetArgumentValueFn = unsafe extern "C" fn(
    h_kernel: ZeKernelHandle,
    arg_index: u32,
    arg_size: usize,
    p_arg_value: *const c_void,
) -> ZeResult;
/// Function-pointer type of `zeCommandListAppendLaunchKernel`.
pub type ZeCommandListAppendLaunchKernelFn = unsafe extern "C" fn(
    h_list: ZeCommandListHandle,
    h_kernel: ZeKernelHandle,
    p_launch_args: *const ZeGroupCount,
    h_signal_event: *mut c_void,
    num_wait_events: u32,
    ph_wait_events: *mut *mut c_void,
) -> ZeResult;
/// Function-pointer type of `zeCommandListAppendMemoryCopy`.
pub type ZeCommandListAppendMemoryCopyFn = unsafe extern "C" fn(
    h_list: ZeCommandListHandle,
    dstptr: *mut c_void,
    srcptr: *const c_void,
    size: usize,
    h_signal_event: *mut c_void,
    num_wait_events: u32,
    ph_wait_events: *mut *mut c_void,
) -> ZeResult;
/// Function-pointer type of `zeCommandListClose`.
pub type ZeCommandListCloseFn = unsafe extern "C" fn(h_list: ZeCommandListHandle) -> ZeResult;
/// Function-pointer type of `zeCommandListReset`.
pub type ZeCommandListResetFn = unsafe extern "C" fn(h_list: ZeCommandListHandle) -> ZeResult;
/// Function-pointer type of `zeCommandQueueExecuteCommandLists`.
pub type ZeCommandQueueExecuteCommandListsFn = unsafe extern "C" fn(
    h_queue: ZeCommandQueueHandle,
    num_lists: u32,
    ph_lists: *const ZeCommandListHandle,
    h_fence: *mut c_void,
) -> ZeResult;
/// Function-pointer type of `zeCommandQueueSynchronize`.
pub type ZeCommandQueueSynchronizeFn =
    unsafe extern "C" fn(h_queue: ZeCommandQueueHandle, timeout: u64) -> ZeResult;

// ── Loader ─────────────────────────────────────────────────────────────────

static LIB: OnceCell<Option<Loaded>> = OnceCell::new();

/// Level Zero entry points resolved from `ze_loader`, kept alive for the process lifetime.
pub struct Loaded {
    _lib: Library,
    /// `zeDriverGet`.
    pub ze_driver_get: ZeDriverGetFn,
    /// `zeDeviceGet`.
    pub ze_device_get: ZeDeviceGetFn,
    /// `zeDeviceGetProperties`.
    pub ze_device_get_properties: ZeDeviceGetPropertiesFn,
    /// `zeDeviceGetCommandQueueGroupProperties`, when exported by the loader.
    pub ze_device_get_command_queue_group_properties:
        Option<ZeDeviceGetCommandQueueGroupPropertiesFn>,
    /// `zeContextCreate`.
    pub ze_context_create: ZeContextCreateFn,
    /// `zeContextDestroy`.
    pub ze_context_destroy: ZeContextDestroyFn,
    /// `zeCommandQueueCreate`.
    pub ze_command_queue_create: ZeCommandQueueCreateFn,
    /// `zeCommandQueueDestroy`.
    pub ze_command_queue_destroy: ZeCommandQueueDestroyFn,
    /// `zeCommandListCreate`.
    pub ze_command_list_create: ZeCommandListCreateFn,
    /// `zeCommandListDestroy`.
    pub ze_command_list_destroy: ZeCommandListDestroyFn,
    /// `zeMemAllocDevice`.
    pub ze_mem_alloc_device: ZeMemAllocDeviceFn,
    /// `zeMemAllocShared`.
    pub ze_mem_alloc_shared: ZeMemAllocSharedFn,
    /// `zeMemFree`.
    pub ze_mem_free: ZeMemFreeFn,
    /// `zeModuleCreate`.
    pub ze_module_create: ZeModuleCreateFn,
    /// `zeModuleDestroy`.
    pub ze_module_destroy: ZeModuleDestroyFn,
    /// `zeKernelCreate`.
    pub ze_kernel_create: ZeKernelCreateFn,
    /// `zeKernelDestroy`.
    pub ze_kernel_destroy: ZeKernelDestroyFn,
    /// `zeKernelSetGroupSize`.
    pub ze_kernel_set_group_size: ZeKernelSetGroupSizeFn,
    /// `zeKernelSetArgumentValue`.
    pub ze_kernel_set_argument_value: ZeKernelSetArgumentValueFn,
    /// `zeCommandListAppendLaunchKernel`.
    pub ze_command_list_append_launch_kernel: ZeCommandListAppendLaunchKernelFn,
    /// `zeCommandListAppendMemoryCopy`.
    pub ze_command_list_append_memory_copy: ZeCommandListAppendMemoryCopyFn,
    /// `zeCommandListClose`.
    pub ze_command_list_close: ZeCommandListCloseFn,
    /// `zeCommandListReset`.
    pub ze_command_list_reset: ZeCommandListResetFn,
    /// `zeCommandQueueExecuteCommandLists`.
    pub ze_command_queue_execute_command_lists: ZeCommandQueueExecuteCommandListsFn,
    /// `zeCommandQueueSynchronize`.
    pub ze_command_queue_synchronize: ZeCommandQueueSynchronizeFn,
}

unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}

#[cfg(target_os = "windows")]
const LIB_CANDIDATES: &[&str] = &["ze_loader.dll"];
#[cfg(any(target_os = "linux", target_os = "android"))]
const LIB_CANDIDATES: &[&str] = &["libze_loader.so.1", "libze_loader.so"];
#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
const LIB_CANDIDATES: &[&str] = &[];

pub(crate) fn loaded() -> Option<&'static Loaded> {
    LIB.get_or_init(load).as_ref()
}

fn load() -> Option<Loaded> {
    for name in LIB_CANDIDATES {
        let lib = match unsafe { Library::new(*name) } {
            Ok(l) => l,
            Err(_) => continue,
        };
        unsafe {
            let init: Symbol<ZeInitFn> = match lib.get(b"zeInit\0") {
                Ok(s) => s,
                Err(_) => continue,
            };
            if init(0) != ZE_RESULT_SUCCESS {
                continue;
            }
            let dg: Symbol<ZeDriverGetFn> = match lib.get(b"zeDriverGet\0") {
                Ok(s) => s,
                Err(_) => continue,
            };
            let devg: Symbol<ZeDeviceGetFn> = match lib.get(b"zeDeviceGet\0") {
                Ok(s) => s,
                Err(_) => continue,
            };
            let devp: Symbol<ZeDeviceGetPropertiesFn> = match lib.get(b"zeDeviceGetProperties\0") {
                Ok(s) => s,
                Err(_) => continue,
            };
            let ze_driver_get = *dg;
            let ze_device_get = *devg;
            let ze_device_get_properties = *devp;
            drop(dg);
            drop(devg);
            drop(devp);
            drop(init);

            let ctx_create: Symbol<ZeContextCreateFn> = match lib.get(b"zeContextCreate\0") {
                Ok(s) => s,
                Err(_) => continue,
            };
            let ctx_destroy: Symbol<ZeContextDestroyFn> = match lib.get(b"zeContextDestroy\0") {
                Ok(s) => s,
                Err(_) => continue,
            };
            let q_create: Symbol<ZeCommandQueueCreateFn> = match lib.get(b"zeCommandQueueCreate\0")
            {
                Ok(s) => s,
                Err(_) => continue,
            };
            let q_destroy: Symbol<ZeCommandQueueDestroyFn> =
                match lib.get(b"zeCommandQueueDestroy\0") {
                    Ok(s) => s,
                    Err(_) => continue,
                };
            let l_create: Symbol<ZeCommandListCreateFn> = match lib.get(b"zeCommandListCreate\0") {
                Ok(s) => s,
                Err(_) => continue,
            };
            let l_destroy: Symbol<ZeCommandListDestroyFn> = match lib.get(b"zeCommandListDestroy\0")
            {
                Ok(s) => s,
                Err(_) => continue,
            };

            let ze_context_create = *ctx_create;
            let ze_context_destroy = *ctx_destroy;
            let ze_command_queue_create = *q_create;
            let ze_command_queue_destroy = *q_destroy;
            let ze_command_list_create = *l_create;
            let ze_command_list_destroy = *l_destroy;
            drop(ctx_create);
            drop(ctx_destroy);
            drop(q_create);
            drop(q_destroy);
            drop(l_create);
            drop(l_destroy);

            macro_rules! sym {
                ($ty:ty, $name:literal) => {{
                    let s: Symbol<$ty> = match lib.get($name) {
                        Ok(s) => s,
                        Err(_) => continue,
                    };
                    let f = *s;
                    drop(s);
                    f
                }};
            }
            let ze_mem_alloc_device = sym!(ZeMemAllocDeviceFn, b"zeMemAllocDevice\0");
            let ze_mem_alloc_shared = sym!(ZeMemAllocSharedFn, b"zeMemAllocShared\0");
            let ze_mem_free = sym!(ZeMemFreeFn, b"zeMemFree\0");
            let ze_module_create = sym!(ZeModuleCreateFn, b"zeModuleCreate\0");
            let ze_module_destroy = sym!(ZeModuleDestroyFn, b"zeModuleDestroy\0");
            let ze_kernel_create = sym!(ZeKernelCreateFn, b"zeKernelCreate\0");
            let ze_kernel_destroy = sym!(ZeKernelDestroyFn, b"zeKernelDestroy\0");
            let ze_kernel_set_group_size = sym!(ZeKernelSetGroupSizeFn, b"zeKernelSetGroupSize\0");
            let ze_kernel_set_argument_value =
                sym!(ZeKernelSetArgumentValueFn, b"zeKernelSetArgumentValue\0");
            let ze_command_list_append_launch_kernel = sym!(
                ZeCommandListAppendLaunchKernelFn,
                b"zeCommandListAppendLaunchKernel\0"
            );
            let ze_command_list_append_memory_copy = sym!(
                ZeCommandListAppendMemoryCopyFn,
                b"zeCommandListAppendMemoryCopy\0"
            );
            let ze_command_list_close = sym!(ZeCommandListCloseFn, b"zeCommandListClose\0");
            let ze_command_list_reset = sym!(ZeCommandListResetFn, b"zeCommandListReset\0");
            let ze_command_queue_execute_command_lists = sym!(
                ZeCommandQueueExecuteCommandListsFn,
                b"zeCommandQueueExecuteCommandLists\0"
            );
            let ze_command_queue_synchronize =
                sym!(ZeCommandQueueSynchronizeFn, b"zeCommandQueueSynchronize\0");

            let ze_device_get_command_queue_group_properties = lib
                .get::<ZeDeviceGetCommandQueueGroupPropertiesFn>(
                    b"zeDeviceGetCommandQueueGroupProperties\0",
                )
                .ok()
                .map(|s| *s);

            return Some(Loaded {
                _lib: lib,
                ze_driver_get,
                ze_device_get,
                ze_device_get_properties,
                ze_device_get_command_queue_group_properties,
                ze_context_create,
                ze_context_destroy,
                ze_command_queue_create,
                ze_command_queue_destroy,
                ze_command_list_create,
                ze_command_list_destroy,
                ze_mem_alloc_device,
                ze_mem_alloc_shared,
                ze_mem_free,
                ze_module_create,
                ze_module_destroy,
                ze_kernel_create,
                ze_kernel_destroy,
                ze_kernel_set_group_size,
                ze_kernel_set_argument_value,
                ze_command_list_append_launch_kernel,
                ze_command_list_append_memory_copy,
                ze_command_list_close,
                ze_command_list_reset,
                ze_command_queue_execute_command_lists,
                ze_command_queue_synchronize,
            });
        }
    }
    None
}

// ── Enumeration ────────────────────────────────────────────────────────────

/// Device record flattened from `ze_device_properties_t` by [`enumerate`].
#[derive(Debug, Clone)]
pub struct EnumeratedDevice {
    /// Global device ordinal across all drivers, in enumeration order.
    pub ordinal: u32,
    /// `ze_device_type_t` of the device.
    pub type_: u32,
    /// PCI vendor ID.
    pub vendor_id: u32,
    /// PCI device ID.
    pub device_id: u32,
    /// Device name, decoded from `ze_device_properties_t::name`.
    pub name: String,
    /// Core clock in kHz, converted from `coreClockRate` (MHz).
    pub core_clock_khz: u32,
    /// Largest single allocation in bytes.
    pub max_mem_alloc_size: u64,
    /// Number of slices.
    pub num_slices: u32,
    /// Number of subslices per slice.
    pub num_subslices_per_slice: u32,
    /// Number of execution units per subslice.
    pub num_eus_per_subslice: u32,
}

/// Whether `ze_loader` loaded and `zeInit` succeeded.
pub fn is_available() -> bool {
    loaded().is_some()
}

/// Lists every device across all Level Zero drivers, in driver walk order.
pub fn enumerate() -> Vec<EnumeratedDevice> {
    let Some(l) = loaded() else { return Vec::new() };
    let mut out = Vec::new();
    let mut ordinal = 0u32;
    unsafe {
        let mut driver_count: u32 = 0;
        if (l.ze_driver_get)(&mut driver_count, core::ptr::null_mut()) != ZE_RESULT_SUCCESS
            || driver_count == 0
        {
            return out;
        }
        let mut drivers = vec![core::ptr::null_mut::<c_void>(); driver_count as usize];
        if (l.ze_driver_get)(&mut driver_count, drivers.as_mut_ptr()) != ZE_RESULT_SUCCESS {
            return out;
        }
        for driver in drivers.into_iter().take(driver_count as usize) {
            let mut dev_count: u32 = 0;
            if (l.ze_device_get)(driver, &mut dev_count, core::ptr::null_mut()) != ZE_RESULT_SUCCESS
                || dev_count == 0
            {
                continue;
            }
            let mut devs = vec![core::ptr::null_mut::<c_void>(); dev_count as usize];
            if (l.ze_device_get)(driver, &mut dev_count, devs.as_mut_ptr()) != ZE_RESULT_SUCCESS {
                continue;
            }
            for dev in devs.into_iter().take(dev_count as usize) {
                let mut props: ZeDeviceProperties = core::mem::zeroed();
                props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                if (l.ze_device_get_properties)(dev, &mut props) != ZE_RESULT_SUCCESS {
                    continue;
                }
                out.push(EnumeratedDevice {
                    ordinal,
                    type_: props.type_,
                    vendor_id: props.vendor_id,
                    device_id: props.device_id,
                    name: c_name_to_string(&props.name),
                    core_clock_khz: props.core_clock_rate.saturating_mul(1000),
                    max_mem_alloc_size: props.max_mem_alloc_size,
                    num_slices: props.num_slices,
                    num_subslices_per_slice: props.num_subslices_per_slice,
                    num_eus_per_subslice: props.num_eus_per_subslice,
                });
                ordinal += 1;
            }
        }
    }
    out
}

fn c_name_to_string(raw: &[core::ffi::c_char]) -> String {
    let bytes: Vec<u8> = raw
        .iter()
        .take_while(|&&c| c != 0)
        // `c_char` is i8 or u8 depending on the target; reinterpret the byte.
        .map(|&c| u8::from_ne_bytes(c.to_ne_bytes()))
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_does_not_panic() {
        let _ = is_available();
        let _ = enumerate();
    }
}
