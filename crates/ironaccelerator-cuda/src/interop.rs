//! Memory interop: legacy CUDA IPC, VMM shareable OS handles, dma-buf export
//! for GPUDirect RDMA, pointer attributes, and the device capability bits
//! that gate them.
//!
//! These are the userspace-reachable halves of what a kernel driver exposes
//! for P2P / GPUDirect RDMA / dma-buf. Each entry point checks the device
//! attribute that governs it first, and reports an absent capability — or a
//! driver too old to export the entry point — as `CUDA_ERROR_NOT_SUPPORTED`
//! (test with [`Error::is_not_supported`]).
//!
//! Platform notes: dma-buf is Linux-only; legacy IPC is governed by
//! `CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED`; Win32 / Win32-KMT shareable
//! handles are Windows-only, POSIX-fd handles Linux-only, fabric handles need
//! an NVSwitch fabric.

use crate::advanced::PhysicalAlloc;
use crate::drv::{self, check, opt_sym, Device, Error, Result, Stream};
use iron_cuda_sys::driver as sys;
use std::ffi::{c_int, c_void};
use std::sync::Arc;

/// Query a device attribute, reading "unknown to this driver" as 0.
fn attr_or_zero(device: &Device, attr: sys::CUdevice_attribute) -> i32 {
    device.attribute(attr).unwrap_or(0)
}

/// `Err(NotSupported)` unless `attr` is non-zero on `device`.
fn require(device: &Device, attr: sys::CUdevice_attribute, op: &'static str) -> Result<()> {
    if attr_or_zero(device, attr) != 0 {
        Ok(())
    } else {
        Err(Error::not_supported(op))
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Capabilities
// ════════════════════════════════════════════════════════════════════════════

/// The interop-relevant device attributes, read in one go. An attribute the
/// loaded driver does not know reads as 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InteropCaps {
    /// Legacy CUDA IPC (`IPC_EVENT_SUPPORTED`).
    pub ipc: bool,
    /// dma-buf export (`DMA_BUF_SUPPORTED`).
    pub dma_buf: bool,
    /// GPUDirect RDMA (`GPU_DIRECT_RDMA_SUPPORTED`).
    pub gpu_direct_rdma: bool,
    /// GPUDirect RDMA on VMM allocations (`GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED`).
    pub gpu_direct_rdma_with_vmm: bool,
    /// Bitmask of `CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_*`.
    pub gpu_direct_rdma_flush_writes_options: i32,
    /// Native ordering of remote writes (`GPU_DIRECT_RDMA_WRITES_ORDERING`).
    pub gpu_direct_rdma_writes_ordering: sys::CUGPUDirectRDMAWritesOrdering,
    /// VMM API (`VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`).
    pub virtual_memory_management: bool,
    /// Shareable-handle types `cuMemCreate` allocations can export as.
    pub handle_posix_fd: bool,
    /// See [`handle_posix_fd`](Self::handle_posix_fd).
    pub handle_win32: bool,
    /// See [`handle_posix_fd`](Self::handle_posix_fd).
    pub handle_win32_kmt: bool,
    /// See [`handle_posix_fd`](Self::handle_posix_fd).
    pub handle_fabric: bool,
    /// Bitmask of handle types the memory pools support (`MEMPOOL_SUPPORTED_HANDLE_TYPES`).
    pub mempool_handle_types: i32,
    /// Multicast objects (`MULTICAST_SUPPORTED`).
    pub multicast: bool,
    /// MPS is enabled for this device (`MPS_ENABLED`).
    pub mps_enabled: bool,
    /// Device–host atomics are native (`HOST_NATIVE_ATOMIC_SUPPORTED`).
    pub host_native_atomics: bool,
    /// Device can coherently access pageable host memory (`PAGEABLE_MEMORY_ACCESS`).
    pub pageable_memory_access: bool,
    /// `cuMemHostRegister` memory is device-accessible at the same address
    /// (`CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM`).
    pub host_pointer_for_registered_mem: bool,
    /// Managed memory (`MANAGED_MEMORY`).
    pub managed_memory: bool,
    /// Host and device may touch managed memory concurrently
    /// (`CONCURRENT_MANAGED_ACCESS`) — required for advise / prefetch.
    pub concurrent_managed_access: bool,
    /// Host accesses managed memory directly, without migration
    /// (`DIRECT_MANAGED_MEM_ACCESS_FROM_HOST`).
    pub direct_managed_mem_access_from_host: bool,
    /// L2 size in bytes (`L2_CACHE_SIZE`).
    pub l2_cache_size: i32,
    /// Maximum persisting-L2 carve-out in bytes (`MAX_PERSISTING_L2_CACHE_SIZE`).
    pub max_persisting_l2_cache_size: i32,
    /// Maximum access-policy window in bytes (`MAX_ACCESS_POLICY_WINDOW_SIZE`).
    pub max_access_policy_window_size: i32,
    /// PCI domain / bus / device ids.
    pub pci_domain_id: i32,
    /// See [`pci_domain_id`](Self::pci_domain_id).
    pub pci_bus_id: i32,
    /// See [`pci_domain_id`](Self::pci_domain_id).
    pub pci_device_id: i32,
}

/// Read [`InteropCaps`] for `device`.
pub fn capabilities(device: &Device) -> InteropCaps {
    use sys::CUdevice_attribute as A;
    let a = |attr| attr_or_zero(device, attr);
    InteropCaps {
        ipc: a(A::IpcEventSupported) != 0,
        dma_buf: a(A::DmaBufSupported) != 0,
        gpu_direct_rdma: a(A::GpuDirectRdmaSupported) != 0,
        gpu_direct_rdma_with_vmm: a(A::GpuDirectRdmaWithCudaVmmSupported) != 0,
        gpu_direct_rdma_flush_writes_options: a(A::GpuDirectRdmaFlushWritesOptions),
        gpu_direct_rdma_writes_ordering: sys::CUGPUDirectRDMAWritesOrdering::from_raw(a(
            A::GpuDirectRdmaWritesOrdering,
        )
            as u32),
        virtual_memory_management: a(A::VirtualMemoryManagementSupported) != 0,
        handle_posix_fd: a(A::HandleTypePosixFileDescriptorSupported) != 0,
        handle_win32: a(A::HandleTypeWin32HandleSupported) != 0,
        handle_win32_kmt: a(A::HandleTypeWin32KmtHandleSupported) != 0,
        handle_fabric: a(A::HandleTypeFabricSupported) != 0,
        mempool_handle_types: a(A::MempoolSupportedHandleTypes),
        multicast: a(A::MulticastSupported) != 0,
        mps_enabled: a(A::MpsEnabled) != 0,
        host_native_atomics: a(A::HostNativeAtomicSupported) != 0,
        pageable_memory_access: a(A::PageableMemoryAccess) != 0,
        host_pointer_for_registered_mem: a(A::CanUseHostPointerForRegisteredMem) != 0,
        managed_memory: a(A::ManagedMemory) != 0,
        concurrent_managed_access: a(A::ConcurrentManagedAccess) != 0,
        direct_managed_mem_access_from_host: a(A::DirectManagedMemAccessFromHost) != 0,
        l2_cache_size: a(A::L2CacheSize),
        max_persisting_l2_cache_size: a(A::MaxPersistingL2CacheSize),
        max_access_policy_window_size: a(A::MaxAccessPolicyWindowSize),
        pci_domain_id: a(A::PciDomainId),
        pci_bus_id: a(A::PciBusId),
        pci_device_id: a(A::PciDeviceId),
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Legacy CUDA IPC
// ════════════════════════════════════════════════════════════════════════════

/// A 64-byte IPC memory handle (`CUipcMemHandle`). Plain bytes: send them to
/// another process however you like, then [`IpcMapping::open`] them there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IpcMemHandle(pub sys::CUipcMemHandle);

impl IpcMemHandle {
    /// The handle's bytes.
    pub fn to_bytes(&self) -> [u8; sys::CU_IPC_HANDLE_SIZE] {
        self.0.reserved.map(|b| u8::from_ne_bytes(b.to_ne_bytes()))
    }
    /// Rebuild a handle from bytes produced by [`to_bytes`](Self::to_bytes).
    pub fn from_bytes(bytes: [u8; sys::CU_IPC_HANDLE_SIZE]) -> Self {
        Self(sys::CUipcMemHandle {
            reserved: bytes.map(|b| b as std::ffi::c_char),
        })
    }
}

/// Export an IPC handle for the device allocation that starts at `ptr`
/// (which must be the base of a `cuMemAlloc`-style allocation, not of a
/// stream-ordered pool allocation). Wraps `cuIpcGetMemHandle`.
pub fn ipc_mem_handle(device: &Device, ptr: sys::CUdeviceptr) -> Result<IpcMemHandle> {
    const OP: &str = "cuIpcGetMemHandle";
    require(device, sys::CUdevice_attribute::IpcEventSupported, OP)?;
    let f = opt_sym(OP, device.drv().cuIpcGetMemHandle)?;
    device.bind()?;
    let mut h = sys::CUipcMemHandle::default();
    unsafe { check(OP, f(&mut h, ptr))? };
    Ok(IpcMemHandle(h))
}

/// Memory of another process mapped through an [`IpcMemHandle`]. Drop unmaps
/// it (`cuIpcCloseMemHandle`).
pub struct IpcMapping {
    ptr: sys::CUdeviceptr,
    device: Arc<Device>,
}

unsafe impl Send for IpcMapping {}
unsafe impl Sync for IpcMapping {}

impl IpcMapping {
    /// Map `handle` into `device`'s context, lazily enabling peer access if
    /// the exporting device differs. Wraps `cuIpcOpenMemHandle_v2` with
    /// `CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS`. A handle cannot be opened in the
    /// process that exported it.
    pub fn open(device: Arc<Device>, handle: &IpcMemHandle) -> Result<Self> {
        const OP: &str = "cuIpcOpenMemHandle_v2";
        require(&device, sys::CUdevice_attribute::IpcEventSupported, OP)?;
        let f = opt_sym(OP, device.drv().cuIpcOpenMemHandle_v2)?;
        device.bind()?;
        let mut ptr: sys::CUdeviceptr = 0;
        unsafe {
            check(
                OP,
                f(&mut ptr, handle.0, sys::CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS),
            )?
        };
        Ok(Self { ptr, device })
    }

    /// Device pointer to the mapped allocation.
    #[inline]
    pub fn device_ptr(&self) -> sys::CUdeviceptr {
        self.ptr
    }
}

impl Drop for IpcMapping {
    fn drop(&mut self) {
        if let Some(close) = self.device.drv().cuIpcCloseMemHandle {
            if self.device.bind().is_ok() {
                unsafe {
                    let _ = close(self.ptr);
                }
            }
        }
    }
}

/// A 64-byte IPC event handle (`CUipcEventHandle`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IpcEventHandle(pub sys::CUipcEventHandle);

impl IpcEventHandle {
    /// The handle's bytes.
    pub fn to_bytes(&self) -> [u8; sys::CU_IPC_HANDLE_SIZE] {
        self.0.reserved.map(|b| u8::from_ne_bytes(b.to_ne_bytes()))
    }
    /// Rebuild a handle from bytes produced by [`to_bytes`](Self::to_bytes).
    pub fn from_bytes(bytes: [u8; sys::CU_IPC_HANDLE_SIZE]) -> Self {
        Self(sys::CUipcEventHandle {
            reserved: bytes.map(|b| b as std::ffi::c_char),
        })
    }
}

/// An interprocess event (`CU_EVENT_INTERPROCESS | CU_EVENT_DISABLE_TIMING`),
/// created locally or opened from another process's [`IpcEventHandle`].
pub struct IpcEvent {
    handle: sys::CUevent,
    device: Arc<Device>,
}

unsafe impl Send for IpcEvent {}
unsafe impl Sync for IpcEvent {}

impl IpcEvent {
    /// Create an interprocess-capable event on `device`. Wraps `cuEventCreate`.
    pub fn new(device: Arc<Device>) -> Result<Self> {
        require(
            &device,
            sys::CUdevice_attribute::IpcEventSupported,
            "cuEventCreate",
        )?;
        device.bind()?;
        let flags =
            sys::CUevent_flags::Interprocess as u32 | sys::CUevent_flags::DisableTiming as u32;
        let mut handle = sys::CUevent::default();
        unsafe {
            check(
                "cuEventCreate",
                (device.drv().cuEventCreate)(&mut handle, flags),
            )?
        };
        Ok(Self { handle, device })
    }

    /// Open an event exported by another process. Wraps `cuIpcOpenEventHandle`.
    pub fn open(device: Arc<Device>, handle: &IpcEventHandle) -> Result<Self> {
        const OP: &str = "cuIpcOpenEventHandle";
        require(&device, sys::CUdevice_attribute::IpcEventSupported, OP)?;
        let f = opt_sym(OP, device.drv().cuIpcOpenEventHandle)?;
        device.bind()?;
        let mut ev = sys::CUevent::default();
        unsafe { check(OP, f(&mut ev, handle.0))? };
        Ok(Self { handle: ev, device })
    }

    /// Export this event for another process. Wraps `cuIpcGetEventHandle`.
    pub fn ipc_handle(&self) -> Result<IpcEventHandle> {
        const OP: &str = "cuIpcGetEventHandle";
        let f = opt_sym(OP, self.device.drv().cuIpcGetEventHandle)?;
        self.device.bind()?;
        let mut h = sys::CUipcEventHandle::default();
        unsafe { check(OP, f(&mut h, self.handle))? };
        Ok(IpcEventHandle(h))
    }

    /// Record the event on `stream`. Wraps `cuEventRecord`.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        unsafe {
            check(
                "cuEventRecord",
                (self.device.drv().cuEventRecord)(self.handle, stream.raw()),
            )
        }
    }

    /// Block until the event completes. Wraps `cuEventSynchronize`.
    pub fn synchronize(&self) -> Result<()> {
        unsafe {
            check(
                "cuEventSynchronize",
                (self.device.drv().cuEventSynchronize)(self.handle),
            )
        }
    }

    /// Raw `CUevent`.
    #[inline]
    pub fn raw(&self) -> sys::CUevent {
        self.handle
    }
}

impl Drop for IpcEvent {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.device.drv().cuEventDestroy_v2)(self.handle);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// VMM shareable handles
// ════════════════════════════════════════════════════════════════════════════

mod os {
    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn CloseHandle(h: *mut std::ffi::c_void) -> i32;
    }
    #[cfg(unix)]
    extern "C" {
        fn close(fd: std::ffi::c_int) -> std::ffi::c_int;
    }

    /// Close a Win32 NT handle. No-op off Windows.
    #[allow(unused_variables)]
    pub(super) fn close_win32(h: *mut std::ffi::c_void) {
        #[cfg(windows)]
        unsafe {
            let _ = CloseHandle(h);
        }
    }

    /// Close a file descriptor. No-op off Unix.
    #[allow(unused_variables)]
    pub(super) fn close_fd(fd: std::ffi::c_int) {
        #[cfg(unix)]
        unsafe {
            let _ = close(fd);
        }
    }
}

/// An OS handle to a VMM allocation, as written by
/// `cuMemExportToShareableHandle`. Owned: drop closes a POSIX fd or Win32 NT
/// handle (a KMT handle and a fabric handle need no closing). Use
/// [`into_raw_fd`](Self::into_raw_fd) / [`into_raw_win32`](Self::into_raw_win32)
/// to hand ownership to the code that sends it to another process.
#[derive(Debug)]
pub enum ShareableHandle {
    /// `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`.
    PosixFd(c_int),
    /// `CU_MEM_HANDLE_TYPE_WIN32` — an NT `HANDLE`.
    Win32(*mut c_void),
    /// `CU_MEM_HANDLE_TYPE_WIN32_KMT` — a `D3DKMT_HANDLE`.
    Win32Kmt(u32),
    /// `CU_MEM_HANDLE_TYPE_FABRIC`.
    Fabric(sys::CUmemFabricHandle),
}

unsafe impl Send for ShareableHandle {}

impl ShareableHandle {
    /// The `CUmemAllocationHandleType` this handle is.
    pub fn handle_type(&self) -> sys::CUmemAllocationHandleType {
        match self {
            Self::PosixFd(_) => sys::CUmemAllocationHandleType::PosixFileDescriptor,
            Self::Win32(_) => sys::CUmemAllocationHandleType::Win32,
            Self::Win32Kmt(_) => sys::CUmemAllocationHandleType::Win32Kmt,
            Self::Fabric(_) => sys::CUmemAllocationHandleType::Fabric,
        }
    }

    /// Give up ownership of a POSIX fd without closing it. `None` (and the
    /// handle is dropped normally) for any other variant.
    pub fn into_raw_fd(self) -> Option<c_int> {
        if let Self::PosixFd(fd) = self {
            std::mem::forget(self);
            Some(fd)
        } else {
            None
        }
    }

    /// Give up ownership of a Win32 NT handle without closing it. `None` (and
    /// the handle is dropped normally) for any other variant.
    pub fn into_raw_win32(self) -> Option<*mut c_void> {
        if let Self::Win32(h) = self {
            std::mem::forget(self);
            Some(h)
        } else {
            None
        }
    }

    /// The `void* osHandle` argument `cuMemImportFromShareableHandle` expects:
    /// the fd / handle value itself, or a pointer to the fabric handle.
    fn as_os_handle(&self) -> *mut c_void {
        match self {
            Self::PosixFd(fd) => *fd as isize as *mut c_void,
            Self::Win32(h) => *h,
            Self::Win32Kmt(h) => *h as usize as *mut c_void,
            Self::Fabric(f) => f as *const sys::CUmemFabricHandle as *mut c_void,
        }
    }
}

impl Drop for ShareableHandle {
    fn drop(&mut self) {
        match *self {
            Self::PosixFd(fd) => os::close_fd(fd),
            Self::Win32(h) => {
                if !h.is_null() {
                    os::close_win32(h)
                }
            }
            Self::Win32Kmt(_) | Self::Fabric(_) => {}
        }
    }
}

fn handle_type_attr(t: sys::CUmemAllocationHandleType) -> Option<sys::CUdevice_attribute> {
    use sys::CUdevice_attribute as A;
    use sys::CUmemAllocationHandleType as T;
    match t {
        T::None => None,
        T::PosixFileDescriptor => Some(A::HandleTypePosixFileDescriptorSupported),
        T::Win32 => Some(A::HandleTypeWin32HandleSupported),
        T::Win32Kmt => Some(A::HandleTypeWin32KmtHandleSupported),
        T::Fabric => Some(A::HandleTypeFabricSupported),
    }
}

/// `true` if `device` can export VMM allocations as `handle_type`.
pub fn supports_handle_type(device: &Device, handle_type: sys::CUmemAllocationHandleType) -> bool {
    handle_type_attr(handle_type).is_some_and(|a| attr_or_zero(device, a) != 0)
}

/// Export `alloc` as an OS handle of `handle_type`. The allocation must have
/// been created with that type requested (see
/// [`PhysicalAllocOptions::handle_type`](crate::advanced::PhysicalAllocOptions::handle_type)).
/// Wraps `cuMemExportToShareableHandle`.
pub fn export_shareable(
    alloc: &PhysicalAlloc,
    handle_type: sys::CUmemAllocationHandleType,
) -> Result<ShareableHandle> {
    const OP: &str = "cuMemExportToShareableHandle";
    let device = alloc.device();
    if !supports_handle_type(device, handle_type) {
        return Err(Error::not_supported(OP));
    }
    let f = opt_sym(OP, device.drv().cuMemExportToShareableHandle)?;
    device.bind()?;
    use sys::CUmemAllocationHandleType as T;
    // Each type writes a differently sized object into `shareableHandle`.
    unsafe {
        match handle_type {
            T::PosixFileDescriptor => {
                let mut fd: c_int = -1;
                check(
                    OP,
                    f(
                        &mut fd as *mut c_int as *mut c_void,
                        alloc.raw(),
                        handle_type,
                        0,
                    ),
                )?;
                Ok(ShareableHandle::PosixFd(fd))
            }
            T::Win32 => {
                let mut h: *mut c_void = std::ptr::null_mut();
                check(
                    OP,
                    f(
                        &mut h as *mut *mut c_void as *mut c_void,
                        alloc.raw(),
                        handle_type,
                        0,
                    ),
                )?;
                Ok(ShareableHandle::Win32(h))
            }
            T::Win32Kmt => {
                let mut h: u32 = 0;
                check(
                    OP,
                    f(
                        &mut h as *mut u32 as *mut c_void,
                        alloc.raw(),
                        handle_type,
                        0,
                    ),
                )?;
                Ok(ShareableHandle::Win32Kmt(h))
            }
            T::Fabric => {
                let mut h = sys::CUmemFabricHandle::default();
                check(
                    OP,
                    f(
                        &mut h as *mut sys::CUmemFabricHandle as *mut c_void,
                        alloc.raw(),
                        handle_type,
                        0,
                    ),
                )?;
                Ok(ShareableHandle::Fabric(h))
            }
            T::None => Err(Error::Precondition {
                op: OP,
                msg: "handle type None cannot be exported".into(),
            }),
        }
    }
}

/// Import a VMM allocation from an OS handle (exported by this or another
/// process) onto `device`. `bytes` is the exporter's allocation size — map
/// the result with [`crate::advanced::VirtualRange::map`]. The handle stays
/// owned by the caller. Wraps `cuMemImportFromShareableHandle`.
pub fn import_shareable(
    device: Arc<Device>,
    handle: &ShareableHandle,
    bytes: usize,
) -> Result<PhysicalAlloc> {
    const OP: &str = "cuMemImportFromShareableHandle";
    let f = opt_sym(OP, device.drv().cuMemImportFromShareableHandle)?;
    device.bind()?;
    let mut h = sys::CUmemGenericAllocationHandle::default();
    unsafe { check(OP, f(&mut h, handle.as_os_handle(), handle.handle_type()))? };
    Ok(PhysicalAlloc::from_owned_handle(
        device,
        h,
        bytes,
        handle.handle_type(),
    ))
}

/// Retain the VMM allocation mapped at `ptr` (a fresh reference, released on
/// drop). Its size is the mapping's (`CU_POINTER_ATTRIBUTE_MAPPING_SIZE`).
/// Wraps `cuMemRetainAllocationHandle`.
pub fn retain_allocation(device: Arc<Device>, ptr: sys::CUdeviceptr) -> Result<PhysicalAlloc> {
    const OP: &str = "cuMemRetainAllocationHandle";
    let f = opt_sym(OP, device.drv().cuMemRetainAllocationHandle)?;
    device.bind()?;
    let bytes = pointer_attr_u64(ptr, sys::CUpointer_attribute::MappingSize)? as usize;
    let allowed = pointer_attr_u64(ptr, sys::CUpointer_attribute::AllowedHandleTypes).unwrap_or(0);
    let handle_type = {
        use sys::CUmemAllocationHandleType as T;
        [T::PosixFileDescriptor, T::Win32, T::Win32Kmt, T::Fabric]
            .into_iter()
            .find(|t| allowed & (*t as u64) != 0)
            .unwrap_or(T::None)
    };
    let mut h = sys::CUmemGenericAllocationHandle::default();
    unsafe { check(OP, f(&mut h, ptr as usize as *mut c_void))? };
    Ok(PhysicalAlloc::from_owned_handle(
        device,
        h,
        bytes,
        handle_type,
    ))
}

/// Access `device` has to the VMM mapping at `ptr`: one of
/// `CU_MEM_ACCESS_FLAGS_PROT_{NONE,READ,READWRITE}`. Wraps `cuMemGetAccess`.
pub fn access_flags(device: &Device, ptr: sys::CUdeviceptr) -> Result<u64> {
    const OP: &str = "cuMemGetAccess";
    let f = opt_sym(OP, device.drv().cuMemGetAccess)?;
    let loc = sys::CUmemLocation {
        kind: sys::CUmemLocationType::Device,
        id: device.ordinal() as i32,
    };
    let mut flags: u64 = 0;
    unsafe { check(OP, f(&mut flags, &loc, ptr))? };
    Ok(flags)
}

// ════════════════════════════════════════════════════════════════════════════
// dma-buf / GPUDirect RDMA
// ════════════════════════════════════════════════════════════════════════════

/// A dma-buf file descriptor for a device address range (Linux). Drop closes
/// it; [`into_raw`](Self::into_raw) hands it off (e.g. to an RDMA NIC's
/// `ibv_reg_dmabuf_mr`).
#[derive(Debug)]
pub struct DmaBufFd(c_int);

impl DmaBufFd {
    /// The file descriptor.
    #[inline]
    pub fn raw(&self) -> c_int {
        self.0
    }
    /// Give up ownership without closing.
    pub fn into_raw(self) -> c_int {
        let fd = self.0;
        std::mem::forget(self);
        fd
    }
}

impl Drop for DmaBufFd {
    fn drop(&mut self) {
        os::close_fd(self.0)
    }
}

/// Export `[ptr, ptr + bytes)` — both host-page aligned, from `cuMemAlloc` or
/// a fully mapped VMM range — as a dma-buf fd. `pcie` requests a mapping via
/// PCIe BAR1 (`CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE`). Wraps
/// `cuMemGetHandleForAddressRange(CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD)`.
pub fn dma_buf_fd(
    device: &Device,
    ptr: sys::CUdeviceptr,
    bytes: usize,
    pcie: bool,
) -> Result<DmaBufFd> {
    const OP: &str = "cuMemGetHandleForAddressRange";
    require(device, sys::CUdevice_attribute::DmaBufSupported, OP)?;
    let f = opt_sym(OP, device.drv().cuMemGetHandleForAddressRange)?;
    device.bind()?;
    let flags = if pcie {
        sys::CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE
    } else {
        0
    };
    let mut fd: c_int = -1;
    unsafe {
        check(
            OP,
            f(
                &mut fd as *mut c_int as *mut c_void,
                ptr,
                bytes,
                sys::CUmemRangeHandleType::DmaBufFd,
                flags,
            ),
        )?
    };
    Ok(DmaBufFd(fd))
}

/// Flush outstanding GPUDirect RDMA writes into `device`'s context so they are
/// visible to `scope`. Requires `CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST`
/// in `GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS`. Wraps
/// `cuFlushGPUDirectRDMAWrites`.
pub fn flush_gpu_direct_rdma_writes(
    device: &Device,
    scope: sys::CUflushGPUDirectRDMAWritesScope,
) -> Result<()> {
    const OP: &str = "cuFlushGPUDirectRDMAWrites";
    let opts = attr_or_zero(
        device,
        sys::CUdevice_attribute::GpuDirectRdmaFlushWritesOptions,
    );
    if opts & sys::CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST == 0 {
        return Err(Error::not_supported(OP));
    }
    let f = opt_sym(OP, device.drv().cuFlushGPUDirectRDMAWrites)?;
    device.bind()?;
    unsafe {
        check(
            OP,
            f(sys::CUflushGPUDirectRDMAWritesTarget::CurrentCtx, scope),
        )
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Pointer attributes
// ════════════════════════════════════════════════════════════════════════════

/// Read a scalar pointer attribute. The driver writes at most 8 bytes for
/// every attribute routed here (ints, booleans, `unsigned long long`s,
/// pointers) into a zeroed 8-byte slot; narrower writes leave the high
/// bytes 0, so the value reads back correctly on the little-endian targets
/// CUDA supports. `P2pTokens` (a 16-byte struct) must never come here.
fn pointer_attr_u64(ptr: sys::CUdeviceptr, attr: sys::CUpointer_attribute) -> Result<u64> {
    debug_assert!(attr != sys::CUpointer_attribute::P2pTokens);
    let d = drv::driver()?;
    let mut v: u64 = 0;
    unsafe {
        check(
            "cuPointerGetAttribute",
            (d.cuPointerGetAttribute)(&mut v as *mut u64 as *mut c_void, attr, ptr),
        )?
    };
    Ok(v)
}

/// Where `ptr` lives (`CU_POINTER_ATTRIBUTE_MEMORY_TYPE`).
pub fn memory_type(ptr: sys::CUdeviceptr) -> Result<sys::CUmemorytype> {
    pointer_attr_u64(ptr, sys::CUpointer_attribute::MemoryType)
        .map(|v| sys::CUmemorytype::from_raw(v as u32))
}

/// Ordinal of the device the allocation at `ptr` belongs to
/// (`CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL`).
pub fn device_ordinal(ptr: sys::CUdeviceptr) -> Result<i32> {
    pointer_attr_u64(ptr, sys::CUpointer_attribute::DeviceOrdinal).map(|v| v as u32 as i32)
}

/// `true` if `ptr` is managed memory (`CU_POINTER_ATTRIBUTE_IS_MANAGED`).
pub fn is_managed(ptr: sys::CUdeviceptr) -> Result<bool> {
    pointer_attr_u64(ptr, sys::CUpointer_attribute::IsManaged).map(|v| v != 0)
}

/// `true` if `ptr` lies in a mapped range (`CU_POINTER_ATTRIBUTE_MAPPED`).
pub fn is_mapped(ptr: sys::CUdeviceptr) -> Result<bool> {
    pointer_attr_u64(ptr, sys::CUpointer_attribute::Mapped).map(|v| v != 0)
}

/// Process-unique id of the allocation at `ptr`
/// (`CU_POINTER_ATTRIBUTE_BUFFER_ID`). Changes when an address is reused.
pub fn buffer_id(ptr: sys::CUdeviceptr) -> Result<u64> {
    pointer_attr_u64(ptr, sys::CUpointer_attribute::BufferId)
}

/// `true` if the allocation at `ptr` can be used for GPUDirect RDMA
/// (`CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE`).
pub fn is_gpu_direct_rdma_capable(ptr: sys::CUdeviceptr) -> Result<bool> {
    pointer_attr_u64(ptr, sys::CUpointer_attribute::IsGpuDirectRdmaCapable).map(|v| v != 0)
}

/// Bitmask of `CUmemAllocationHandleType`s the allocation at `ptr` can be
/// exported as (`CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES`).
pub fn allowed_handle_types(ptr: sys::CUdeviceptr) -> Result<u64> {
    pointer_attr_u64(ptr, sys::CUpointer_attribute::AllowedHandleTypes)
}

/// Whether synchronous memory operations on `ptr`'s allocation are fully
/// synchronous (`CU_POINTER_ATTRIBUTE_SYNC_MEMOPS`).
pub fn sync_memops(ptr: sys::CUdeviceptr) -> Result<bool> {
    pointer_attr_u64(ptr, sys::CUpointer_attribute::SyncMemops).map(|v| v != 0)
}

/// Force synchronous memory operations on `ptr`'s allocation to be fully
/// synchronous — required for memory shared with a third-party device via
/// GPUDirect RDMA. Wraps `cuPointerSetAttribute(CU_POINTER_ATTRIBUTE_SYNC_MEMOPS)`.
pub fn set_sync_memops(ptr: sys::CUdeviceptr, enable: bool) -> Result<()> {
    let d = drv::driver()?;
    let v: u32 = enable as u32;
    unsafe {
        check(
            "cuPointerSetAttribute",
            (d.cuPointerSetAttribute)(
                &v as *const u32 as *const c_void,
                sys::CUpointer_attribute::SyncMemops,
                ptr,
            ),
        )
    }
}

/// The commonly needed pointer attributes in one struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointerInfo {
    /// See [`memory_type`].
    pub memory_type: sys::CUmemorytype,
    /// See [`device_ordinal`].
    pub device_ordinal: i32,
    /// See [`is_managed`].
    pub is_managed: bool,
    /// See [`is_mapped`].
    pub is_mapped: bool,
    /// See [`buffer_id`].
    pub buffer_id: u64,
    /// See [`sync_memops`].
    pub sync_memops: bool,
}

/// Read [`PointerInfo`] for `ptr`.
pub fn pointer_info(ptr: sys::CUdeviceptr) -> Result<PointerInfo> {
    Ok(PointerInfo {
        memory_type: memory_type(ptr)?,
        device_ordinal: device_ordinal(ptr)?,
        is_managed: is_managed(ptr)?,
        is_mapped: is_mapped(ptr)?,
        buffer_id: buffer_id(ptr)?,
        sync_memops: sync_memops(ptr)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipc_handle_bytes_round_trip() {
        let mut b = [0u8; sys::CU_IPC_HANDLE_SIZE];
        for (i, x) in b.iter_mut().enumerate() {
            *x = (i * 7) as u8;
        }
        assert_eq!(IpcMemHandle::from_bytes(b).to_bytes(), b);
        assert_eq!(IpcEventHandle::from_bytes(b).to_bytes(), b);
    }

    #[test]
    fn shareable_handle_types() {
        let h = ShareableHandle::Win32Kmt(7);
        assert_eq!(h.handle_type(), sys::CUmemAllocationHandleType::Win32Kmt);
        assert_eq!(h.into_raw_win32(), None);
        let h = ShareableHandle::Win32(std::ptr::null_mut());
        assert_eq!(h.into_raw_win32(), Some(std::ptr::null_mut()));
    }
}
