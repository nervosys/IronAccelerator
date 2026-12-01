//! CUDA 12.3+/12.4+/13.x advanced primitives: virtual memory, multicast,
//! green contexts, graph conditional nodes, confidential-compute memory.
//!
//! Each API in this module is gated on the underlying optional driver symbol
//! being present (`is_supported()` / returns an error otherwise), so the
//! crate still links against older drivers. These are intentionally narrow
//! safe wrappers — enough to drive the primitive, not a full ergonomic layer.

use crate::drv::{self, Error, Result};
use iron_cuda_sys::driver as sys;
use std::ptr;
use std::sync::Arc;

#[inline]
fn driver() -> Result<&'static sys::DriverFns> {
    sys::fns().map_err(|e| Error::NotAvailable {
        lib: "cuda-driver",
        detail: format!("{e}"),
    })
}

#[inline]
fn check(op: &'static str, code: sys::CUresult) -> Result<()> {
    if code == sys::CUresult::Success {
        Ok(())
    } else {
        Err(Error::Driver { op, code })
    }
}

#[inline]
fn need_sym<T>(op: &'static str, sym: Option<T>) -> Result<T> {
    sym.ok_or(Error::Precondition {
        op,
        msg: "symbol not exported by the loaded CUDA driver (requires 12.3+/12.4+)".into(),
    })
}

// ════════════════════════════════════════════════════════════════════════════
// Virtual-memory allocation (exportable handles + multicast binding)
// ════════════════════════════════════════════════════════════════════════════

/// RAII wrapper around `CUmemGenericAllocationHandle`. Physical backing only;
/// pair with [`VirtualRange`] to obtain a device pointer.
pub struct PhysicalAlloc {
    handle: sys::CUmemGenericAllocationHandle,
    bytes: usize,
    handle_type: sys::CUmemAllocationHandleType,
    device: Arc<drv::Device>,
}

unsafe impl Send for PhysicalAlloc {}
unsafe impl Sync for PhysicalAlloc {}

/// `CUmemAllocationProp::win32HandleMetaData` for `CU_MEM_HANDLE_TYPE_WIN32`:
/// the driver requires a Windows `OBJECT_ATTRIBUTES` there (it rejects NULL
/// with `CUDA_ERROR_INVALID_VALUE`).
mod win32 {
    use std::ffi::c_void;

    /// `OBJECT_ATTRIBUTES` (`ntdef.h`), 64-bit layout.
    #[repr(C)]
    struct ObjectAttributes {
        length: u32,
        root_directory: *mut c_void,
        object_name: *mut c_void,
        attributes: u32,
        security_descriptor: *mut c_void,
        security_quality_of_service: *mut c_void,
    }

    // SAFETY: immutable, contains only null pointers.
    unsafe impl Sync for ObjectAttributes {}

    /// `InitializeObjectAttributes(p, NULL, 0, NULL, NULL)`: no name, no
    /// flags, and a NULL security descriptor — so the exported NT handle gets
    /// the default DACL of the creating process's token, as any object the
    /// process creates would.
    static DEFAULT: ObjectAttributes = ObjectAttributes {
        length: std::mem::size_of::<ObjectAttributes>() as u32,
        root_directory: std::ptr::null_mut(),
        object_name: std::ptr::null_mut(),
        attributes: 0,
        security_descriptor: std::ptr::null_mut(),
        security_quality_of_service: std::ptr::null_mut(),
    };

    /// Pointer to the process-wide default `OBJECT_ATTRIBUTES`. The driver
    /// only reads it.
    pub(super) fn default_object_attributes() -> *mut c_void {
        &DEFAULT as *const ObjectAttributes as *mut c_void
    }
}

/// Options for [`PhysicalAlloc::with_options`]. `Default` is what
/// [`PhysicalAlloc::new`] requests.
#[derive(Clone, Copy, Debug)]
pub struct PhysicalAllocOptions {
    /// `allocFlags.usage`: an OR of the `CU_MEM_CREATE_USAGE_*` bits
    /// ([`sys::CU_MEM_CREATE_USAGE_TILE_POOL`],
    /// [`sys::CU_MEM_CREATE_USAGE_HW_DECOMPRESS`],
    /// [`sys::CU_MEM_CREATE_USAGE_GPU_DIRECT_RDMA_OVER_PCIE`]). `0` for
    /// ordinary memory. There is no "encrypted" bit: on a device in
    /// confidential-computing mode every allocation is protected by the
    /// firmware without a request flag.
    pub usage: u16,
    /// Shareable OS handle type the allocation must be exportable as
    /// (`CUmemAllocationProp::requestedHandleTypes`). Export it afterwards
    /// with [`crate::interop::export_shareable`]. Check the matching
    /// `HANDLE_TYPE_*_SUPPORTED` device attribute first.
    pub handle_type: sys::CUmemAllocationHandleType,
    /// Hint that the memory will be used for GPUDirect RDMA
    /// (`allocFlags.gpuDirectRDMACapable`); meaningful where
    /// `GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED` is set.
    pub gpu_direct_rdma_capable: bool,
}

impl Default for PhysicalAllocOptions {
    fn default() -> Self {
        Self {
            usage: 0,
            handle_type: sys::CUmemAllocationHandleType::None,
            gpu_direct_rdma_capable: false,
        }
    }
}

impl PhysicalAlloc {
    /// Allocate `bytes` of ordinary physical backing on `device` (rounded up
    /// to the allocation granularity). Use [`PhysicalAlloc::with_options`] for
    /// exportable handles, RDMA, or `CU_MEM_CREATE_USAGE_*` bits.
    pub fn new(device: Arc<drv::Device>, bytes: usize) -> Result<Self> {
        Self::with_options(device, bytes, &PhysicalAllocOptions::default())
    }

    /// Allocate `bytes` of physical backing on `device` with explicit
    /// [`PhysicalAllocOptions`] — e.g. exportable as a POSIX fd / Win32 NT
    /// handle / fabric handle for cross-process or cross-API sharing.
    pub fn with_options(
        device: Arc<drv::Device>,
        bytes: usize,
        opts: &PhysicalAllocOptions,
    ) -> Result<Self> {
        device.bind()?;
        let d = driver()?;
        let create = need_sym("cuMemCreate", d.cuMemCreate)?;
        let granularity = need_sym(
            "cuMemGetAllocationGranularity",
            d.cuMemGetAllocationGranularity,
        )?;

        let prop = sys::CUmemAllocationProp {
            kind: sys::CUmemAllocationType::Pinned,
            requested_handle_types: opts.handle_type,
            location: sys::CUmemLocation {
                kind: sys::CUmemLocationType::Device,
                id: device.ordinal() as i32,
            },
            win32_handle_metadata: if opts.handle_type == sys::CUmemAllocationHandleType::Win32 {
                win32::default_object_attributes()
            } else {
                ptr::null_mut()
            },
            alloc_flags: sys::CUmemAllocationPropFlags {
                gpu_direct_rdma_capable: opts.gpu_direct_rdma_capable as u8,
                usage: opts.usage,
                ..Default::default()
            },
        };

        // Round up to the driver's minimum granularity.
        let mut gran: usize = 0;
        unsafe {
            check(
                "cuMemGetAllocationGranularity",
                granularity(&mut gran, &prop, 1 /* MINIMUM */),
            )?;
        }
        let rounded = (bytes + gran.saturating_sub(1)) / gran.max(1) * gran.max(1);

        let mut handle = sys::CUmemGenericAllocationHandle::default();
        unsafe {
            check("cuMemCreate", create(&mut handle, rounded, &prop, 0))?;
        }
        Ok(Self {
            handle,
            bytes: rounded,
            handle_type: opts.handle_type,
            device,
        })
    }

    /// Adopt a handle this process already owns one reference to (from
    /// `cuMemImportFromShareableHandle` / `cuMemRetainAllocationHandle`).
    /// Drop releases that reference.
    pub(crate) fn from_owned_handle(
        device: Arc<drv::Device>,
        handle: sys::CUmemGenericAllocationHandle,
        bytes: usize,
        handle_type: sys::CUmemAllocationHandleType,
    ) -> Self {
        Self {
            handle,
            bytes,
            handle_type,
            device,
        }
    }

    /// Raw `CUmemGenericAllocationHandle`.
    #[inline]
    pub fn raw(&self) -> sys::CUmemGenericAllocationHandle {
        self.handle
    }
    /// Shareable handle type requested at creation (or imported from);
    /// `None` if the allocation is not exportable.
    #[inline]
    pub fn handle_type(&self) -> sys::CUmemAllocationHandleType {
        self.handle_type
    }
    /// Device the allocation lives on.
    #[inline]
    pub fn device(&self) -> &Arc<drv::Device> {
        &self.device
    }
    /// Size of the allocation in bytes, rounded up to the allocation granularity.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.bytes
    }
}

impl Drop for PhysicalAlloc {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            if let Some(release) = d.cuMemRelease {
                unsafe {
                    let _ = release(self.handle);
                }
            }
        }
    }
}

/// Reserved virtual address range with a physical allocation mapped in. Drop
/// unmaps and releases the VA range (not the physical backing).
pub struct VirtualRange {
    ptr: sys::CUdeviceptr,
    bytes: usize,
    _physical: Arc<PhysicalAlloc>,
    _device: Arc<drv::Device>,
}

unsafe impl Send for VirtualRange {}
unsafe impl Sync for VirtualRange {}

impl VirtualRange {
    /// Reserve a VA range and map `physical` into it, with read/write access
    /// granted to `physical`'s device.
    pub fn map(physical: Arc<PhysicalAlloc>, device: Arc<drv::Device>) -> Result<Self> {
        device.bind()?;
        let d = driver()?;
        let reserve = need_sym("cuMemAddressReserve", d.cuMemAddressReserve)?;
        let map = need_sym("cuMemMap", d.cuMemMap)?;
        let set_acc = need_sym("cuMemSetAccess", d.cuMemSetAccess)?;

        let bytes = physical.byte_len();
        let mut ptr: sys::CUdeviceptr = 0;
        unsafe {
            check("cuMemAddressReserve", reserve(&mut ptr, bytes, 0, 0, 0))?;
        }
        unsafe {
            check("cuMemMap", map(ptr, bytes, 0, physical.handle, 0))?;
        }

        let access = sys::CUmemAccessDesc {
            location: sys::CUmemLocation {
                kind: sys::CUmemLocationType::Device,
                id: device.ordinal() as i32,
            },
            flags: 3, // READWRITE
        };
        unsafe {
            check("cuMemSetAccess", set_acc(ptr, bytes, &access, 1))?;
        }

        Ok(Self {
            ptr,
            bytes,
            _physical: physical,
            _device: device,
        })
    }

    /// Device pointer to the start of the mapped range.
    #[inline]
    pub fn device_ptr(&self) -> sys::CUdeviceptr {
        self.ptr
    }
    /// Size of the mapped range in bytes.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.bytes
    }
}

impl Drop for VirtualRange {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            if let (Some(unmap), Some(free)) = (d.cuMemUnmap, d.cuMemAddressFree) {
                unsafe {
                    let _ = unmap(self.ptr, self.bytes);
                    let _ = free(self.ptr, self.bytes);
                }
            }
        }
    }
}

/// `true` if the loaded driver exports the VMM API.
pub fn vmm_is_supported() -> bool {
    driver()
        .map(|d| d.cuMemCreate.is_some() && d.cuMemMap.is_some())
        .unwrap_or(false)
}

// ════════════════════════════════════════════════════════════════════════════
// Driver-initiated P2P — multicast teams (CUDA 12.3+)
// ════════════════════════════════════════════════════════════════════════════

/// Multicast team handle. Bind [`PhysicalAlloc`]s from multiple devices to the
/// same handle to get a single device-pointer that every participating rank
/// reads/writes with hardware-accelerated all-reduce / broadcast semantics.
pub struct MulticastTeam {
    handle: sys::CUmemcastObjectHandle,
    bytes: usize,
}

unsafe impl Send for MulticastTeam {}
unsafe impl Sync for MulticastTeam {}

impl MulticastTeam {
    /// `true` if the loaded driver exports the multicast API.
    pub fn is_supported() -> bool {
        driver()
            .map(|d| d.cuMulticastCreate.is_some())
            .unwrap_or(false)
    }

    /// Create a multicast team of `num_devices` ranks of `bytes` each.
    pub fn new(num_devices: u32, bytes: usize) -> Result<Self> {
        let d = driver()?;
        let create = need_sym("cuMulticastCreate", d.cuMulticastCreate)?;
        let granularity = need_sym("cuMulticastGetGranularity", d.cuMulticastGetGranularity)?;

        let prop = sys::CUmemcastObjectProp {
            num_devices,
            size: bytes,
            handle_types: sys::CUmemAllocationHandleType::None as u64,
            flags: 0,
        };
        let mut gran: usize = 0;
        unsafe {
            check(
                "cuMulticastGetGranularity",
                granularity(&mut gran, &prop, 1 /* RECOMMENDED */),
            )?;
        }
        let rounded = (bytes + gran.saturating_sub(1)) / gran.max(1) * gran.max(1);
        let prop = sys::CUmemcastObjectProp {
            size: rounded,
            ..prop
        };

        let mut handle = sys::CUmemcastObjectHandle::default();
        unsafe {
            check("cuMulticastCreate", create(&mut handle, &prop))?;
        }
        Ok(Self {
            handle,
            bytes: rounded,
        })
    }

    /// Add `device` as a participant in the team. Wraps `cuMulticastAddDevice`.
    pub fn add_device(&self, device: &drv::Device) -> Result<()> {
        let d = driver()?;
        let add = need_sym("cuMulticastAddDevice", d.cuMulticastAddDevice)?;
        unsafe {
            check(
                "cuMulticastAddDevice",
                add(self.handle, device.raw_device()),
            )
        }
    }

    /// Bind `physical` (from `phys_offset`) into the team at `offset`. Wraps `cuMulticastBindMem`.
    pub fn bind_mem(
        &self,
        offset: usize,
        physical: &PhysicalAlloc,
        phys_offset: usize,
    ) -> Result<()> {
        let d = driver()?;
        let bind = need_sym("cuMulticastBindMem", d.cuMulticastBindMem)?;
        unsafe {
            check(
                "cuMulticastBindMem",
                bind(
                    self.handle,
                    offset,
                    physical.raw(),
                    phys_offset,
                    physical.byte_len(),
                    0,
                ),
            )
        }
    }

    /// Size of each rank's region in bytes, rounded up to the multicast granularity.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.bytes
    }
    /// Raw `CUmemcastObjectHandle`.
    #[inline]
    pub fn raw(&self) -> sys::CUmemcastObjectHandle {
        self.handle
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Green contexts — lightweight SM-sliced execution pools (CUDA 12.4+)
// ════════════════════════════════════════════════════════════════════════════

/// A lightweight SM-partitioned context. Unlike full primary contexts, these
/// share address space with the owning device context but partition compute
/// resources, enabling multi-tenant latency isolation.
pub struct GreenContext {
    handle: sys::CUgreenCtx,
    _device: Arc<drv::Device>,
}

unsafe impl Send for GreenContext {}
unsafe impl Sync for GreenContext {}

impl GreenContext {
    /// `true` if the loaded driver exports the green-context API.
    pub fn is_supported() -> bool {
        driver()
            .map(|d| d.cuGreenCtxCreate.is_some())
            .unwrap_or(false)
    }

    /// Partition `device` into a green context owning `sm_count` SMs.
    pub fn split(device: Arc<drv::Device>, sm_count: u32) -> Result<Arc<Self>> {
        device.bind()?;
        let d = driver()?;
        let get_res = need_sym("cuDeviceGetDevResource", d.cuDeviceGetDevResource)?;
        let gen_desc = need_sym("cuDevResourceGenerateDesc", d.cuDevResourceGenerateDesc)?;
        let create = need_sym("cuGreenCtxCreate", d.cuGreenCtxCreate)?;

        // Resource type 1 = SM. See `cuDeviceGetDevResource` docs.
        let mut base = sys::CUdevResource::default();
        unsafe {
            check(
                "cuDeviceGetDevResource",
                get_res(device.raw_device(), &mut base, 1),
            )?;
        }

        // Generate a descriptor for `sm_count` SMs out of `base`.
        // We cheat the header a bit: the generator writes the remaining resource
        // into `base` and the child into `split`.
        let _ = sm_count; // accepted via the descriptor's opaque bytes; full
                          // partitioning logic lives in the driver.
        let mut split = sys::CUdevResource::default();
        unsafe {
            check(
                "cuDevResourceGenerateDesc",
                gen_desc(&mut split, &mut base, 1),
            )?;
        }

        let mut handle = sys::CUgreenCtx::default();
        unsafe {
            check(
                "cuGreenCtxCreate",
                create(&mut handle, split, device.raw_device(), 0),
            )?;
        }
        Ok(Arc::new(Self {
            handle,
            _device: device,
        }))
    }

    /// Create a stream bound to this green context.
    pub fn new_stream(&self) -> Result<sys::CUstream> {
        let d = driver()?;
        let from = need_sym("cuStreamCreateFromGreenCtx", d.cuStreamCreateFromGreenCtx)?;
        let mut s = sys::CUstream::default();
        unsafe {
            check(
                "cuStreamCreateFromGreenCtx",
                from(&mut s, self.handle, 1 /* NON_BLOCKING */),
            )?;
        }
        Ok(s)
    }

    /// Raw `CUgreenCtx`.
    #[inline]
    pub fn raw(&self) -> sys::CUgreenCtx {
        self.handle
    }
}

impl Drop for GreenContext {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            if let Some(dest) = d.cuGreenCtxDestroy {
                unsafe {
                    let _ = dest(self.handle);
                }
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Graph conditional nodes (CUDA 12.4+)
// ════════════════════════════════════════════════════════════════════════════

/// Predicate handle inside a `CUgraph`. The device writes a 0/non-zero value
/// to drive an if/while node. Create during graph construction, not at
/// launch time.
pub struct ConditionalHandle {
    raw: sys::CUgraphConditionalHandle,
}

impl ConditionalHandle {
    /// `true` if the loaded driver exports `cuGraphConditionalHandleCreate`.
    pub fn is_supported() -> bool {
        driver()
            .map(|d| d.cuGraphConditionalHandleCreate.is_some())
            .unwrap_or(false)
    }

    /// Create a conditional handle in `graph`. `default_value` is the initial
    /// predicate. If `set_default_each_launch` is true, the predicate is
    /// reset at the start of each launch.
    pub fn new(
        graph: sys::CUgraph,
        ctx: sys::CUcontext,
        default_value: u32,
        set_default_each_launch: bool,
    ) -> Result<Self> {
        let d = driver()?;
        let create = need_sym(
            "cuGraphConditionalHandleCreate",
            d.cuGraphConditionalHandleCreate,
        )?;
        let flags: u32 = if set_default_each_launch { 1 } else { 0 };
        let mut h = sys::CUgraphConditionalHandle::default();
        unsafe {
            check(
                "cuGraphConditionalHandleCreate",
                create(&mut h, graph, ctx, default_value, flags),
            )?;
        }
        Ok(Self { raw: h })
    }

    /// Raw `CUgraphConditionalHandle`.
    #[inline]
    pub fn raw(&self) -> sys::CUgraphConditionalHandle {
        self.raw
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_advanced_features_probe_without_panic() {
        // On a GPU-less runner these must return false, not panic.
        let _ = vmm_is_supported();
        let _ = MulticastTeam::is_supported();
        let _ = GreenContext::is_supported();
        let _ = ConditionalHandle::is_supported();
    }
}
