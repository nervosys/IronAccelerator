//! CUDA Driver API (`libcuda.so` / `nvcuda.dll`). Targets 13.2.
//!
//! Only the functions IronAccelerator's safe layer actually uses are bound.
//! If you need a new one, add it to [`DriverFns`] and `DriverFns::load`.

use crate::loader::{sym, try_load, LoadError, LoaderResult};
use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{LazyLock, OnceLock};

// ── opaque handles ──────────────────────────────────────────────────────────

#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUcontext(pub *mut c_void);
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUstream(pub *mut c_void);
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUevent(pub *mut c_void);
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUmodule(pub *mut c_void);
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUfunction(pub *mut c_void);

// ── cudarc-compatibility opaque-pointer aliases ────────────────────────────
//
// cudarc declares its handles as opaque pointer typedefs:
//   pub struct CUstream_st { _unused: [u8; 0] }
//   pub type CUstream = *mut CUstream_st;
// Some downstream code casts via these opaque pointer types
// (`*mut CUstream_st`). Provide them as zero-sized opaque structs so code
// like `ptr as *mut iron_cuda_sys::driver::CUstream_st` resolves.
// These do NOT replace [`CUstream`] — they're solely for opaque-pointer-cast
// compatibility with cudarc-shaped call sites during migration.

/// cudarc-style opaque-pointer counterpart of [`CUstream`].
/// Use `*mut CUstream_st` where cudarc-shaped pointer-typedef APIs expect it.
#[repr(C)]
pub struct CUstream_st {
    _unused: [u8; 0],
}

/// cudarc-style opaque-pointer counterpart of [`CUevent`].
#[repr(C)]
pub struct CUevent_st {
    _unused: [u8; 0],
}

/// cudarc-style opaque-pointer counterpart of [`CUmodule`].
#[repr(C)]
pub struct CUmod_st {
    _unused: [u8; 0],
}

/// cudarc-style opaque-pointer counterpart of [`CUfunction`].
#[repr(C)]
pub struct CUfunc_st {
    _unused: [u8; 0],
}
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUgraph(pub *mut c_void);
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUgraphExec(pub *mut c_void);

ffi_code! {
    /// `CUgraphExecUpdateResult` — why an in-place graph update succeeded or
    /// failed. Per `cuda.h` `CUgraphExecUpdateResult_enum`.
    #[allow(non_camel_case_types)]
    pub struct CUgraphExecUpdateResult_enum {
        CU_GRAPH_EXEC_UPDATE_SUCCESS = 0x0,
        CU_GRAPH_EXEC_UPDATE_ERROR = 0x1,
        CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED = 0x2,
        CU_GRAPH_EXEC_UPDATE_ERROR_NODE_TYPE_CHANGED = 0x3,
        CU_GRAPH_EXEC_UPDATE_ERROR_FUNCTION_CHANGED = 0x4,
        CU_GRAPH_EXEC_UPDATE_ERROR_PARAMETERS_CHANGED = 0x5,
        CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED = 0x6,
        CU_GRAPH_EXEC_UPDATE_ERROR_UNSUPPORTED_FUNCTION_CHANGE = 0x7,
        CU_GRAPH_EXEC_UPDATE_ERROR_ATTRIBUTES_CHANGED = 0x8,
    }
}

/// `CUgraphExecUpdateResultInfo_st` — result-info struct out-parameter of
/// `cuGraphExecUpdate_v2`. Field order matches `cuda.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
#[allow(non_camel_case_types)]
pub struct CUgraphExecUpdateResultInfo_st {
    pub result: CUgraphExecUpdateResult_enum,
    pub errorNode: CUgraphNode,
    pub errorFromNode: CUgraphNode,
}
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUmemPool(pub *mut c_void);

/// `CUmemPool_attribute_enum`, in header order (the enum starts at 1). The
/// release threshold is the key one for retain-on-free behaviour. The three
/// `Reuse*` attributes are `int` booleans; the rest are `cuuint64_t`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum CUmemPool_attribute {
    ReuseFollowEventDependencies = 1,
    ReuseAllowOpportunistic = 2,
    ReuseAllowInternalDependencies = 3,
    /// `cuuint64_t` — pool releases memory back to OS only when usage
    /// exceeds this many bytes. Set to `u64::MAX` to retain forever
    /// (CUDA caching-allocator pattern). Default is 0 (release every free).
    ReleaseThreshold = 4,
    ReservedMemCurrent = 5,
    ReservedMemHigh = 6,
    UsedMemCurrent = 7,
    UsedMemHigh = 8,
}

impl CUmemPool_attribute {
    /// cudarc-compatibility alias.
    #[allow(non_upper_case_globals)]
    pub const CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: Self = Self::ReleaseThreshold;
}

// ── CUDA 12.3+/12.4+/13.x additions (optional symbols) ──────────────────────

/// Virtual-memory allocation handle (`CUmemGenericAllocationHandle`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUmemGenericAllocationHandle(pub u64);

/// Multicast team handle. Added in CUDA 12.3.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUmemcastObjectHandle(pub u64);

/// Green context. Added in CUDA 12.4.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUgreenCtx(pub *mut c_void);

/// Opaque resource descriptor for green-context partitioning.
#[repr(transparent)]
#[derive(Copy, Clone, Debug)]
pub struct CUdevResource(pub [u8; 48]); // 48-byte opaque struct per the header
impl Default for CUdevResource {
    fn default() -> Self {
        Self([0u8; 48])
    }
}

/// Graph conditional handle (if/while predicate). Added in CUDA 12.4.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUgraphConditionalHandle(pub u64);

/// Graph node handle.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUgraphNode(pub *mut c_void);

unsafe impl Send for CUgreenCtx {}
unsafe impl Sync for CUgreenCtx {}
unsafe impl Send for CUgraphNode {}
unsafe impl Sync for CUgraphNode {}

/// `CUmemAllocationType`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CUmemAllocationType {
    Invalid = 0,
    Pinned = 1,
}

/// `CUmemLocationType`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CUmemLocationType {
    Invalid = 0,
    Device = 1,
    Host = 2,
    HostNuma = 3,
    HostNumaCurrent = 4,
}

/// `CUmemAllocationHandleType`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CUmemAllocationHandleType {
    None = 0,
    PosixFileDescriptor = 1,
    Win32 = 2,
    Win32Kmt = 4,
    Fabric = 8,
}

/// Flags bit-field for `CUmemAllocationProp`. CUDA 13 adds the bit for
/// confidential-computing / encrypted memory regions.
///
/// **Header mismatch:** CUDA 13.5 `cuda.h` defines no `ENCRYPT` usage bit;
/// `0x2` there is [`CU_MEM_CREATE_USAGE_HW_DECOMPRESS`]. Kept for API
/// compatibility pending review.
pub const CU_MEM_CREATE_USAGE_ENCRYPT: u32 = 1 << 1;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUmemLocation {
    pub kind: CUmemLocationType,
    pub id: c_int,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUmemAllocationProp {
    pub kind: CUmemAllocationType,
    pub requested_handle_types: CUmemAllocationHandleType,
    pub location: CUmemLocation,
    pub win32_handle_metadata: *mut c_void,
    pub alloc_flags: CUmemAllocationPropFlags,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct CUmemAllocationPropFlags {
    pub compression_type: u8,
    pub gpu_direct_rdma_capable: u8,
    pub usage: u16, // bitfield — OR of CU_MEM_CREATE_USAGE_* (encrypted, etc.)
    pub reserved: [u8; 4],
}

/// `CUmemPoolProps`: properties for `cuMemPoolCreate`. 88 bytes, matching
/// the CUDA 12.2+ layout (`maxSize` and `usage` carved out of the original
/// 64-byte reserved tail; zero for both means "driver default").
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUmemPoolProps {
    pub alloc_type: CUmemAllocationType,
    pub handle_types: CUmemAllocationHandleType,
    pub location: CUmemLocation,
    pub win32_security_attributes: *mut c_void,
    pub max_size: usize,
    pub usage: u16,
    pub reserved: [u8; 54],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: u32, // CUmemAccess_flags: None=0, Read=1, ReadWrite=3
}

ffi_code! {
    /// Graph-node type.
    pub struct CUgraphNodeType {
        Kernel = 0,
        Memcpy = 1,
        Memset = 2,
        Host = 3,
        Graph = 4,
        Empty = 5,
        WaitEvent = 6,
        EventRecord = 7,
        ExtSemasSignal = 8,
        ExtSemasWait = 9,
        MemAlloc = 10,
        MemFree = 11,
        BatchMemOp = 12,
        Conditional = 13,
    }
}

impl CUgraphNodeType {
    /// cudarc-compatibility aliases (CU_GRAPH_NODE_TYPE_*).
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_KERNEL: Self = Self::Kernel;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_MEMCPY: Self = Self::Memcpy;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_MEMSET: Self = Self::Memset;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_HOST: Self = Self::Host;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_GRAPH: Self = Self::Graph;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_EMPTY: Self = Self::Empty;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_WAIT_EVENT: Self = Self::WaitEvent;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_EVENT_RECORD: Self = Self::EventRecord;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL: Self = Self::ExtSemasSignal;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT: Self = Self::ExtSemasWait;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_MEM_ALLOC: Self = Self::MemAlloc;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_MEM_FREE: Self = Self::MemFree;
    #[allow(non_upper_case_globals)]
    pub const CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: Self = Self::BatchMemOp;
}

/// Conditional-node type.
#[repr(u32)]
#[derive(Copy, Clone, Debug)]
pub enum CUgraphConditionalNodeType {
    If = 0,
    While = 1,
    Switch = 2,
}

/// Device ordinal (i32). Not a pointer — the driver actually passes this by value.
pub type CUdevice = c_int;

/// Device-side pointer. 64-bit on every supported platform.
pub type CUdeviceptr = u64;

unsafe impl Send for CUcontext {}
unsafe impl Sync for CUcontext {}
unsafe impl Send for CUstream {}
unsafe impl Sync for CUstream {}
unsafe impl Send for CUevent {}
unsafe impl Sync for CUevent {}
unsafe impl Send for CUmodule {}
unsafe impl Sync for CUmodule {}
unsafe impl Send for CUfunction {}
unsafe impl Sync for CUfunction {}
unsafe impl Send for CUgraph {}
unsafe impl Sync for CUgraph {}
unsafe impl Send for CUgraphExec {}
unsafe impl Sync for CUgraphExec {}
unsafe impl Send for CUmemPool {}
unsafe impl Sync for CUmemPool {}

// ── result codes (subset, with `Ok` = 0) ───────────────────────────────────

ffi_code! {
    pub struct CUresult {
        Success = 0,
        InvalidValue = 1,
        OutOfMemory = 2,
        NotInitialized = 3,
        Deinitialized = 4,
        NoDevice = 100,
        InvalidDevice = 101,
        InvalidContext = 201,
        MapFailed = 205,
        UnmapFailed = 206,
        ArrayIsMapped = 207,
        AlreadyMapped = 208,
        NoBinaryForGpu = 209,
        AlreadyAcquired = 210,
        NotMapped = 211,
        /// `CUDA_ERROR_UNSUPPORTED_LIMIT` — the `CUlimit` is not supported.
        UnsupportedLimit = 215,
        /// `CUDA_ERROR_PEER_ACCESS_UNSUPPORTED`.
        PeerAccessUnsupported = 217,
        InvalidSource = 300,
        FileNotFound = 301,
        SharedObjectSymbolNotFound = 302,
        SharedObjectInitFailed = 303,
        OperatingSystem = 304,
        InvalidHandle = 400,
        NotFound = 500,
        NotReady = 600,
        /// `CUDA_ERROR_ILLEGAL_ADDRESS` — a kernel touched an invalid address.
        IllegalAddress = 700,
        LaunchOutOfResources = 701,
        LaunchTimeout = 702,
        PeerAccessAlreadyEnabled = 704,
        /// `CUDA_ERROR_PEER_ACCESS_NOT_ENABLED` — `cuCtxDisablePeerAccess` on a
        /// pair that was never enabled.
        PeerAccessNotEnabled = 705,
        ContextIsDestroyed = 709,
        /// `CUDA_ERROR_LAUNCH_FAILED` — an exception occurred on the device.
        LaunchFailed = 719,
        /// `CUDA_ERROR_NOT_PERMITTED`.
        NotPermitted = 800,
        /// `CUDA_ERROR_NOT_SUPPORTED` — the operation is not supported on this
        /// device / platform (e.g. IPC or dma-buf on Windows).
        NotSupported = 801,
        StreamCaptureUnsupported = 900,
        Unknown = 999,
    }
}

impl CUresult {
    /// cudarc-compatibility alias: equivalent to [`CUresult::Success`].
    /// Lets `cudarc::driver::sys::CUresult::CUDA_SUCCESS`-style call sites
    /// migrate to `iron_cuda_sys::driver::CUresult::CUDA_SUCCESS` with no
    /// other change. Same memory representation as `Success` (variant 0).
    #[allow(non_upper_case_globals)]
    pub const CUDA_SUCCESS: Self = Self::Success;

    #[inline]
    pub fn ok(self) -> Result<(), Self> {
        if self == Self::Success {
            Ok(())
        } else {
            Err(self)
        }
    }
    #[inline]
    pub fn is_ok(self) -> bool {
        self == Self::Success
    }
}

// ── attribute / flag enums we need ─────────────────────────────────────────

#[repr(i32)]
#[derive(Debug, Clone, Copy)]
pub enum CUdevice_attribute {
    MaxThreadsPerBlock = 1,
    MaxSharedMemoryPerBlock = 8,
    TotalConstantMemory = 9,
    WarpSize = 10,
    MaxRegistersPerBlock = 12,
    ClockRate = 13,
    MultiprocessorCount = 16,
    IntegrationType = 18,
    ComputeCapabilityMajor = 75,
    ComputeCapabilityMinor = 76,
    PciBusId = 33,
    PciDeviceId = 34,
    PciDomainId = 50,
    MemoryClockRate = 36,
    GlobalMemoryBusWidth = 37,
    L2CacheSize = 38,
    MaxThreadsPerMultiProcessor = 39,
    AsyncEngineCount = 40,
    UnifiedAddressing = 41,
    StreamPrioritiesSupported = 78,
    CooperativeLaunch = 95,
    ConcurrentManagedAccess = 89,
    ComputePreemptionSupported = 90,
    ComputeMode = 20,
    ManagedMemory = 83,
    MultiGpuBoard = 84,
    MemoryPoolsSupported = 115,
    // ── P2P / GPUDirect RDMA / dma-buf / UVM / L2 (CUDA 13.5 `cuda.h`) ──
    HostNativeAtomicSupported = 86,
    PageableMemoryAccess = 88,
    CanUseHostPointerForRegisteredMem = 91,
    DirectManagedMemAccessFromHost = 101,
    VirtualMemoryManagementSupported = 102,
    HandleTypePosixFileDescriptorSupported = 103,
    HandleTypeWin32HandleSupported = 104,
    HandleTypeWin32KmtHandleSupported = 105,
    MaxPersistingL2CacheSize = 108,
    MaxAccessPolicyWindowSize = 109,
    GpuDirectRdmaWithCudaVmmSupported = 110,
    GpuDirectRdmaSupported = 116,
    /// Bitmask of `CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_*`.
    GpuDirectRdmaFlushWritesOptions = 117,
    /// A [`CUGPUDirectRDMAWritesOrdering`] value.
    GpuDirectRdmaWritesOrdering = 118,
    MempoolSupportedHandleTypes = 119,
    DmaBufSupported = 124,
    IpcEventSupported = 125,
    HandleTypeFabricSupported = 128,
    MulticastSupported = 132,
    MpsEnabled = 133,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy)]
pub enum CUevent_flags {
    Default = 0x0,
    BlockingSync = 0x1,
    DisableTiming = 0x2,
    Interprocess = 0x4,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy)]
pub enum CUstreamCaptureMode {
    Global = 0,
    ThreadLocal = 1,
    Relaxed = 2,
}

impl CUstreamCaptureMode {
    /// cudarc-compatibility alias.
    #[allow(non_upper_case_globals)]
    pub const CU_STREAM_CAPTURE_MODE_GLOBAL: Self = Self::Global;
    /// cudarc-compatibility alias.
    #[allow(non_upper_case_globals)]
    pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: Self = Self::ThreadLocal;
    /// cudarc-compatibility alias.
    #[allow(non_upper_case_globals)]
    pub const CU_STREAM_CAPTURE_MODE_RELAXED: Self = Self::Relaxed;
}

/// cudarc-style type alias for [`CUstreamCaptureMode`] (matches the
/// `_enum` suffix bindgen produces).
#[allow(non_camel_case_types)]
pub type CUstreamCaptureMode_enum = CUstreamCaptureMode;

#[repr(u32)]
#[derive(Debug, Clone, Copy)]
pub enum CUhostAllocFlags {
    Default = 0x0,
    Portable = 0x1,
    Mapped = 0x2,
    WriteCombined = 0x4,
}

/// Per-function tunables. The IDs match the CUDA driver `CUfunction_attribute`
/// enum so they can be passed directly to `cuFuncSetAttribute` /
/// `cuFuncGetAttribute`.
#[repr(i32)]
#[derive(Debug, Clone, Copy)]
pub enum CUfunction_attribute {
    MaxThreadsPerBlock = 0,
    SharedSizeBytes = 1,
    ConstSizeBytes = 2,
    LocalSizeBytes = 3,
    NumRegs = 4,
    PtxVersion = 5,
    BinaryVersion = 6,
    CacheModeCa = 7,
    /// **Hopper+ / required for >48 KB dynamic shared memory.**
    MaxDynamicSharedSizeBytes = 8,
    PreferredSharedMemoryCarveout = 9,
    ClusterSizeMustBeSet = 10,
    RequiredClusterWidth = 11,
    RequiredClusterHeight = 12,
    RequiredClusterDepth = 13,
}

impl CUfunction_attribute {
    #[allow(non_upper_case_globals)]
    pub const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: Self = Self::MaxThreadsPerBlock;
    #[allow(non_upper_case_globals)]
    pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: Self = Self::SharedSizeBytes;
    #[allow(non_upper_case_globals)]
    pub const CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: Self = Self::ConstSizeBytes;
    #[allow(non_upper_case_globals)]
    pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: Self = Self::LocalSizeBytes;
    #[allow(non_upper_case_globals)]
    pub const CU_FUNC_ATTRIBUTE_NUM_REGS: Self = Self::NumRegs;
    #[allow(non_upper_case_globals)]
    pub const CU_FUNC_ATTRIBUTE_PTX_VERSION: Self = Self::PtxVersion;
    #[allow(non_upper_case_globals)]
    pub const CU_FUNC_ATTRIBUTE_BINARY_VERSION: Self = Self::BinaryVersion;
    #[allow(non_upper_case_globals)]
    pub const CU_FUNC_ATTRIBUTE_CACHE_MODE_CA: Self = Self::CacheModeCa;
    #[allow(non_upper_case_globals)]
    pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: Self =
        Self::MaxDynamicSharedSizeBytes;
    #[allow(non_upper_case_globals)]
    pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: Self =
        Self::PreferredSharedMemoryCarveout;
}

impl CUdevice_attribute {
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: Self = Self::MaxThreadsPerBlock;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: Self = Self::MaxSharedMemoryPerBlock;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY: Self = Self::TotalConstantMemory;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: Self = Self::WarpSize;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK: Self = Self::MaxRegistersPerBlock;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: Self = Self::ClockRate;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: Self = Self::MultiprocessorCount;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: Self = Self::ComputeCapabilityMajor;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: Self = Self::ComputeCapabilityMinor;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: Self = Self::PciBusId;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: Self = Self::PciDeviceId;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: Self = Self::PciDomainId;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: Self = Self::MemoryClockRate;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: Self = Self::GlobalMemoryBusWidth;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: Self = Self::L2CacheSize;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: Self =
        Self::MaxThreadsPerMultiProcessor;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT: Self = Self::AsyncEngineCount;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: Self = Self::CooperativeLaunch;
    #[allow(non_upper_case_globals)]
    pub const CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED: Self = Self::MemoryPoolsSupported;
}

/// 16-byte device UUID, matches the CUDA driver `CUuuid` struct.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CUuuid {
    pub bytes: [u8; 16],
}

pub const CU_STREAM_DEFAULT: u32 = 0x0;
pub const CU_STREAM_NON_BLOCKING: u32 = 0x1;

// ── IPC, shareable handles, dma-buf, pointer attributes ─────────────────────
//
// Every value below is transcribed from CUDA 13.5 `cuda.h`.

/// `CU_IPC_HANDLE_SIZE` — byte size of an IPC event / memory handle.
pub const CU_IPC_HANDLE_SIZE: usize = 64;

/// `CUipcMemHandle` (`CUipcMemHandle_st`): opaque 64-byte handle naming a
/// device allocation for another process. Passed **by value** to
/// `cuIpcOpenMemHandle_v2`.
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq)]
pub struct CUipcMemHandle {
    pub reserved: [c_char; CU_IPC_HANDLE_SIZE],
}

/// `CUipcEventHandle` (`CUipcEventHandle_st`): opaque 64-byte handle naming an
/// interprocess event. Passed **by value** to `cuIpcOpenEventHandle`.
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq)]
pub struct CUipcEventHandle {
    pub reserved: [c_char; CU_IPC_HANDLE_SIZE],
}

impl Default for CUipcMemHandle {
    fn default() -> Self {
        Self {
            reserved: [0; CU_IPC_HANDLE_SIZE],
        }
    }
}
impl Default for CUipcEventHandle {
    fn default() -> Self {
        Self {
            reserved: [0; CU_IPC_HANDLE_SIZE],
        }
    }
}
impl std::fmt::Debug for CUipcMemHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CUipcMemHandle([..64])")
    }
}
impl std::fmt::Debug for CUipcEventHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CUipcEventHandle([..64])")
    }
}

/// `CUmemFabricHandle` (`CUmemFabricHandle_st`): the 64-byte shareable handle
/// written by `cuMemExportToShareableHandle` for `CU_MEM_HANDLE_TYPE_FABRIC`.
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq)]
pub struct CUmemFabricHandle {
    pub data: [u8; CU_IPC_HANDLE_SIZE],
}
impl Default for CUmemFabricHandle {
    fn default() -> Self {
        Self {
            data: [0; CU_IPC_HANDLE_SIZE],
        }
    }
}
impl std::fmt::Debug for CUmemFabricHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CUmemFabricHandle([..64])")
    }
}

/// `CUipcMem_flags::CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS` — the only flag
/// `cuIpcOpenMemHandle_v2` accepts.
pub const CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: c_uint = 0x1;

/// `CUmemAttach_flags` — `cuMemAllocManaged` / `cuStreamAttachMemAsync`.
pub const CU_MEM_ATTACH_GLOBAL: c_uint = 0x1;
/// See [`CU_MEM_ATTACH_GLOBAL`].
pub const CU_MEM_ATTACH_HOST: c_uint = 0x2;
/// See [`CU_MEM_ATTACH_GLOBAL`].
pub const CU_MEM_ATTACH_SINGLE: c_uint = 0x4;

/// `CU_DEVICE_CPU` — the device ordinal standing for the host in managed-
/// memory advice / prefetch / range attributes.
pub const CU_DEVICE_CPU: CUdevice = -1;
/// `CU_DEVICE_INVALID` — "no device", as reported by range attributes.
pub const CU_DEVICE_INVALID: CUdevice = -2;

/// `CUmemAccess_flags` values, as written by `cuMemGetAccess` (it writes an
/// `unsigned long long`, so these are plain integers).
pub const CU_MEM_ACCESS_FLAGS_PROT_NONE: u64 = 0x0;
/// See [`CU_MEM_ACCESS_FLAGS_PROT_NONE`].
pub const CU_MEM_ACCESS_FLAGS_PROT_READ: u64 = 0x1;
/// See [`CU_MEM_ACCESS_FLAGS_PROT_NONE`].
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: u64 = 0x3;

/// `CUmemAllocationProp::allocFlags::usage` bits (`CU_MEM_CREATE_USAGE_*`).
pub const CU_MEM_CREATE_USAGE_TILE_POOL: u16 = 0x1;
/// See [`CU_MEM_CREATE_USAGE_TILE_POOL`].
pub const CU_MEM_CREATE_USAGE_HW_DECOMPRESS: u16 = 0x2;
/// See [`CU_MEM_CREATE_USAGE_TILE_POOL`].
pub const CU_MEM_CREATE_USAGE_GPU_DIRECT_RDMA_OVER_PCIE: u16 = 0x4;

/// `CUmemRangeHandleType` — handle kinds for `cuMemGetHandleForAddressRange`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CUmemRangeHandleType {
    DmaBufFd = 0x1,
}

/// `CUmemRangeFlags::CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE`.
pub const CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE: u64 = 0x1;

/// `CUpointer_attribute` — passed in to `cuPointerGetAttribute` /
/// `cuPointerSetAttribute`. The driver writes raw data (ints, pointers,
/// `u64`s) for each, not this enum.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum CUpointer_attribute {
    Context = 1,
    MemoryType = 2,
    DevicePointer = 3,
    HostPointer = 4,
    P2pTokens = 5,
    SyncMemops = 6,
    BufferId = 7,
    IsManaged = 8,
    DeviceOrdinal = 9,
    IsLegacyCudaIpcCapable = 10,
    RangeStartAddr = 11,
    RangeSize = 12,
    Mapped = 13,
    AllowedHandleTypes = 14,
    IsGpuDirectRdmaCapable = 15,
    AccessFlags = 16,
    MempoolHandle = 17,
    MappingSize = 18,
    MappingBaseAddr = 19,
    MemoryBlockId = 20,
    IsHwDecompressCapable = 21,
    LocalityDomainOrdinal = 22,
}

ffi_code! {
    /// `CUmemorytype` — written by `cuPointerGetAttribute(MEMORY_TYPE)`.
    pub struct CUmemorytype {
        Host = 0x01,
        Device = 0x02,
        Array = 0x03,
        Unified = 0x04,
    }
}

/// `CUdevice_P2PAttribute` — passed in to `cuDeviceGetP2PAttribute`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum CUdevice_P2PAttribute {
    /// Relative performance of the link (lower is better).
    PerformanceRank = 0x01,
    /// P2P access is enabled-able.
    AccessSupported = 0x02,
    /// Native atomics over the link are supported.
    NativeAtomicSupported = 0x03,
    /// Accessing CUDA arrays over the link is supported. The header also
    /// names this value `CU_DEVICE_P2P_ATTRIBUTE_ACCESS_ACCESS_SUPPORTED`.
    CudaArrayAccessSupported = 0x04,
    /// Only a subset of native atomics is supported over the link.
    OnlyPartialNativeAtomicSupported = 0x05,
}

/// `CUflushGPUDirectRDMAWritesOptions` bits, as reported by
/// `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS`.
pub const CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST: i32 = 1 << 0;
/// See [`CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST`].
pub const CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_MEMOPS: i32 = 1 << 1;

ffi_code! {
    /// `CUGPUDirectRDMAWritesOrdering` — value of
    /// `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING`.
    pub struct CUGPUDirectRDMAWritesOrdering {
        None = 0,
        Owner = 100,
        AllDevices = 200,
    }
}

/// `CUflushGPUDirectRDMAWritesScope` — passed in to `cuFlushGPUDirectRDMAWrites`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CUflushGPUDirectRDMAWritesScope {
    ToOwner = 100,
    ToAllDevices = 200,
}

/// `CUflushGPUDirectRDMAWritesTarget` — passed in to `cuFlushGPUDirectRDMAWrites`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CUflushGPUDirectRDMAWritesTarget {
    CurrentCtx = 0,
}

// ── managed memory (UVM) ────────────────────────────────────────────────────

/// `CUmem_advise` — passed in to `cuMemAdvise_v2`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum CUmem_advise {
    SetReadMostly = 1,
    UnsetReadMostly = 2,
    SetPreferredLocation = 3,
    UnsetPreferredLocation = 4,
    SetAccessedBy = 5,
    UnsetAccessedBy = 6,
}

/// `CUmem_range_attribute` — passed in to `cuMemRangeGetAttribute`, which
/// writes raw `int`s (or an `int` array for `AccessedBy`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum CUmem_range_attribute {
    ReadMostly = 1,
    PreferredLocation = 2,
    AccessedBy = 3,
    LastPrefetchLocation = 4,
    PreferredLocationType = 5,
    PreferredLocationId = 6,
    LastPrefetchLocationType = 7,
    LastPrefetchLocationId = 8,
}

// ── context limits / persisting L2 / stream attributes ─────────────────────

/// `CUlimit` — passed in to `cuCtxSetLimit` / `cuCtxGetLimit`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CUlimit {
    StackSize = 0x00,
    PrintfFifoSize = 0x01,
    MallocHeapSize = 0x02,
    DevRuntimeSyncDepth = 0x03,
    DevRuntimePendingLaunchCount = 0x04,
    MaxL2FetchGranularity = 0x05,
    PersistingL2CacheSize = 0x06,
    ShmemSize = 0x07,
    CigEnabled = 0x08,
    CigShmemFallbackEnabled = 0x09,
    PerBlockMemorySize = 0x0A,
}

ffi_code! {
    /// `CUaccessProperty` — L2 hit/miss policy inside a
    /// [`CUaccessPolicyWindow`]. A newtype because `cuStreamGetAttribute`
    /// writes it back.
    pub struct CUaccessProperty {
        Normal = 0,
        Streaming = 1,
        Persisting = 2,
    }
}

/// `CUaccessPolicyWindow` (`CUaccessPolicyWindow_st`): an L2 access-policy
/// window over `[base_ptr, base_ptr + num_bytes)`. 32 bytes on 64-bit.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
#[allow(non_snake_case)]
pub struct CUaccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hitRatio: f32,
    pub hitProp: CUaccessProperty,
    pub missProp: CUaccessProperty,
}

ffi_code! {
    /// `CUsynchronizationPolicy` — value of the stream synchronization-policy
    /// attribute.
    pub struct CUsynchronizationPolicy {
        Auto = 1,
        Spin = 2,
        Yield = 3,
        BlockingSync = 4,
    }
}

/// `CUlaunchMemSyncDomainMap` (`CUlaunchMemSyncDomainMap_st`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CUlaunchMemSyncDomainMap {
    pub default_: u8,
    pub remote: u8,
}

/// `CUstreamAttrID` — the `CUlaunchAttributeID` values the header defines
/// `CU_STREAM_ATTRIBUTE_*` aliases for. Passed in to `cuStreamSetAttribute`
/// / `cuStreamGetAttribute`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CUstreamAttrID {
    AccessPolicyWindow = 1,
    SynchronizationPolicy = 3,
    Priority = 8,
    MemSyncDomainMap = 9,
    MemSyncDomain = 10,
}

/// `CUstreamAttrValue` = `CUlaunchAttributeValue` (`CUlaunchAttributeValue_union`).
///
/// The header pads the union to 64 bytes (`char pad[64]`); its alignment is
/// that of its pointer-bearing members (8). Only the members meaningful for
/// stream attributes are modelled by name; `pad` covers the rest, so the
/// size and alignment match the header exactly.
#[repr(C)]
#[derive(Copy, Clone)]
#[allow(non_snake_case)]
pub union CUstreamAttrValue {
    pub pad: [c_char; 64],
    pub accessPolicyWindow: CUaccessPolicyWindow,
    pub cooperative: c_int,
    pub syncPolicy: CUsynchronizationPolicy,
    pub priority: c_int,
    pub memSyncDomainMap: CUlaunchMemSyncDomainMap,
    /// `CUlaunchMemSyncDomain` (`DEFAULT = 0`, `REMOTE = 1`).
    pub memSyncDomain: u32,
    /// Forces the 8-byte alignment the C union gets from its pointer members.
    pub _align: u64,
}

impl Default for CUstreamAttrValue {
    fn default() -> Self {
        Self { pad: [0; 64] }
    }
}

// ── function pointer table ─────────────────────────────────────────────────

#[allow(clippy::type_complexity)]
pub struct DriverFns {
    pub cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cuDriverGetVersion: unsafe extern "C" fn(*mut c_int) -> CUresult,

    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cuDeviceGetAttribute:
        unsafe extern "C" fn(*mut c_int, CUdevice_attribute, CUdevice) -> CUresult,
    pub cuDeviceTotalMem_v2: unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult,
    pub cuDeviceCanAccessPeer: unsafe extern "C" fn(*mut c_int, CUdevice, CUdevice) -> CUresult,
    pub cuDeviceGetUuid_v2: unsafe extern "C" fn(*mut CUuuid, CUdevice) -> CUresult,

    pub cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRelease_v2: unsafe extern "C" fn(CUdevice) -> CUresult,

    pub cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuCtxGetCurrent: unsafe extern "C" fn(*mut CUcontext) -> CUresult,
    pub cuCtxPushCurrent_v2: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuCtxPopCurrent_v2: unsafe extern "C" fn(*mut CUcontext) -> CUresult,
    pub cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,
    pub cuCtxEnablePeerAccess: unsafe extern "C" fn(CUcontext, c_uint) -> CUresult,

    pub cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cuStreamCreateWithPriority: unsafe extern "C" fn(*mut CUstream, c_uint, c_int) -> CUresult,
    pub cuStreamDestroy_v2: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamQuery: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamWaitEvent: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult,
    pub cuStreamGetPriorityRange: unsafe extern "C" fn(*mut c_int, *mut c_int) -> CUresult,

    pub cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cuEventDestroy_v2: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult,

    pub cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemAllocAsync: unsafe extern "C" fn(*mut CUdeviceptr, usize, CUstream) -> CUresult,
    pub cuMemGetInfo_v2: unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult,
    pub cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemFreeAsync: unsafe extern "C" fn(CUdeviceptr, CUstream) -> CUresult,
    pub cuMemsetD8Async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    pub cuMemcpyHtoDAsync_v2:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cuMemcpyDtoHAsync_v2:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    /// Synchronous variants. Block the calling thread until the copy is
    /// complete. Use these when you would otherwise issue `Async_v2` +
    /// `cuStreamSynchronize` — the synchronous form skips the per-call
    /// stream-state machinery and is ~10-20 % faster on small-to-medium
    /// transfers (matches cudarc's `clone_dtoh` behaviour).
    pub cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cuMemcpyDtoDAsync_v2:
        unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    /// Cross-device async memcpy. Either or both contexts must allow peer
    /// access; the call enqueues on `stream` (which belongs to the *source*
    /// context, per the CUDA driver contract).
    pub cuMemcpyPeerAsync: unsafe extern "C" fn(
        CUdeviceptr, // dst
        CUcontext,   // dst ctx
        CUdeviceptr, // src
        CUcontext,   // src ctx
        usize,
        CUstream,
    ) -> CUresult,
    pub cuMemHostAlloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
    pub cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CUresult,
    /// Page-lock an existing host allocation so the CUDA driver can DMA
    /// directly to/from it without staging through an internal pinned
    /// bounce buffer. The flag word controls portability across contexts
    /// and write-combined semantics; `0` is the default suitable for
    /// general use. Used by IA's host-registration cache to make repeated
    /// transfers of the same buffer bandwidth-optimal.
    pub cuMemHostRegister_v2: unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CUresult,
    pub cuMemHostUnregister: unsafe extern "C" fn(*mut c_void) -> CUresult,
    /// Profiler control. Brackets between `cuProfilerStart`/`cuProfilerStop`
    /// define a "capture range" that `nsys` / `ncu` with `--capture-range=
    /// cudaProfilerApi` will exclusively trace. Required to measure
    /// graph-replayed kernels (which `nsys` otherwise sees as one opaque
    /// `cuGraphLaunch`).
    pub cuProfilerStart: unsafe extern "C" fn() -> CUresult,
    pub cuProfilerStop: unsafe extern "C" fn() -> CUresult,

    pub cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cuModuleGetFunction:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    /// Look up a device-side `__constant__` / `__device__` symbol by name.
    /// Returns its device pointer and byte size.
    pub cuModuleGetGlobal_v2:
        unsafe extern "C" fn(*mut CUdeviceptr, *mut usize, CUmodule, *const c_char) -> CUresult,

    pub cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint, // grid
        c_uint,
        c_uint,
        c_uint, // block
        c_uint, // shared mem bytes
        CUstream,
        *mut *mut c_void, // kernel params
        *mut *mut c_void, // extra
    ) -> CUresult,
    /// Cooperative-groups launch. Same arg order as `cuLaunchKernel`,
    /// minus the `extra` slot. The kernel must be compiled with
    /// `--cooperative-groups` and all blocks must fit on the device
    /// simultaneously.
    pub cuLaunchCooperativeKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
    ) -> CUresult,

    /// Read a per-function attribute (e.g. `MaxDynamicSharedSizeBytes`).
    pub cuFuncGetAttribute:
        unsafe extern "C" fn(*mut c_int, CUfunction_attribute, CUfunction) -> CUresult,
    /// Set a per-function attribute. Required to opt in to >48 KiB of
    /// dynamic shared memory and to set cluster dims on Hopper+.
    pub cuFuncSetAttribute:
        unsafe extern "C" fn(CUfunction, CUfunction_attribute, c_int) -> CUresult,

    /// Query a device's **default** stream-ordered memory pool. The pool
    /// returned is the one `cuMemAllocAsync` draws from when called without
    /// an explicit pool — i.e. the one IronAccelerator's allocator uses.
    pub cuDeviceGetDefaultMemPool: unsafe extern "C" fn(*mut CUmemPool, CUdevice) -> CUresult,

    /// Set a pool attribute. **The single most important call here is
    /// `ReleaseThreshold = u64::MAX`** — without it, every free returns
    /// memory to the OS at next sync, costing remap latency on the next
    /// allocation. With it set, the pool retains memory across free/alloc
    /// cycles (the CUDA caching-allocator pattern PyTorch/cudarc use).
    pub cuMemPoolSetAttribute:
        unsafe extern "C" fn(CUmemPool, CUmemPool_attribute, *mut c_void) -> CUresult,

    /// Query a pool attribute.
    pub cuMemPoolGetAttribute:
        unsafe extern "C" fn(CUmemPool, CUmemPool_attribute, *mut c_void) -> CUresult,

    /// Create an explicit stream-ordered memory pool.
    pub cuMemPoolCreate: unsafe extern "C" fn(*mut CUmemPool, *const CUmemPoolProps) -> CUresult,

    /// Destroy a pool. Outstanding allocations keep its resources alive until
    /// they are freed; the call itself returns immediately.
    pub cuMemPoolDestroy: unsafe extern "C" fn(CUmemPool) -> CUresult,

    /// Stream-ordered allocation drawn from an explicit pool.
    pub cuMemAllocFromPoolAsync:
        unsafe extern "C" fn(*mut CUdeviceptr, usize, CUmemPool, CUstream) -> CUresult,

    /// Release unused pool memory back to the OS down to `minBytesToKeep`.
    pub cuMemPoolTrimTo: unsafe extern "C" fn(CUmemPool, usize) -> CUresult,

    /// Returns the maximum number of active thread blocks per SM for the
    /// given function with the supplied block-size and dynamic shmem usage.
    /// Use with `MultiprocessorCount` device attribute for occupancy-based
    /// grid sizing.
    pub cuOccupancyMaxActiveBlocksPerMultiprocessor: unsafe extern "C" fn(
        *mut c_int,
        CUfunction,
        c_int, // block size
        usize, // dynamic shmem bytes
    ) -> CUresult,

    pub cuStreamBeginCapture_v2: unsafe extern "C" fn(CUstream, CUstreamCaptureMode) -> CUresult,
    pub cuStreamEndCapture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    /// Capture-status query — out-param is a `CUstreamCaptureStatus` (C int:
    /// 0=NONE, 1=ACTIVE, 2=INVALIDATED). Used to pin which op invalidates a
    /// graph capture.
    pub cuStreamIsCapturing: unsafe extern "C" fn(CUstream, *mut i32) -> CUresult,
    pub cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    pub cuGraphInstantiateWithFlags:
        unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    pub cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
    pub cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,

    /// In-place patch of an instantiated graph (CUDA 12.0+). Hot-path fast
    /// path: a re-captured decode graph with same topology can be applied to
    /// an existing exec in ~µs vs ~10× slower full re-instantiation.
    pub cuGraphExecUpdate_v2:
        unsafe extern "C" fn(CUgraphExec, CUgraph, *mut CUgraphExecUpdateResultInfo_st) -> CUresult,

    /// Enumerate nodes in a graph. Used for graph inspection / validation.
    pub cuGraphGetNodes: unsafe extern "C" fn(CUgraph, *mut CUgraphNode, *mut usize) -> CUresult,

    /// Query a node's type. Used to validate graph topology after capture.
    pub cuGraphNodeGetType: unsafe extern "C" fn(CUgraphNode, *mut CUgraphNodeType) -> CUresult,

    // ── Optional / CUDA 12.3+ additions. All loaded via sym_opt so the crate
    // ── still links on older drivers; callers probe with `is_some()`.
    /// Virtual-memory allocation — physical backing. Needed for encrypted
    /// and multicast-bindable memory.
    pub cuMemCreate: Option<
        unsafe extern "C" fn(
            *mut CUmemGenericAllocationHandle,
            usize,
            *const CUmemAllocationProp,
            u64,
        ) -> CUresult,
    >,
    pub cuMemRelease: Option<unsafe extern "C" fn(CUmemGenericAllocationHandle) -> CUresult>,
    pub cuMemAddressReserve:
        Option<unsafe extern "C" fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, u64) -> CUresult>,
    pub cuMemAddressFree: Option<unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult>,
    pub cuMemMap: Option<
        unsafe extern "C" fn(
            CUdeviceptr,
            usize,
            usize,
            CUmemGenericAllocationHandle,
            u64,
        ) -> CUresult,
    >,
    pub cuMemUnmap: Option<unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult>,
    pub cuMemSetAccess:
        Option<unsafe extern "C" fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize) -> CUresult>,
    pub cuMemGetAllocationGranularity:
        Option<unsafe extern "C" fn(*mut usize, *const CUmemAllocationProp, u32) -> CUresult>,

    /// Multicast (driver-initiated collectives). CUDA 12.3+.
    pub cuMulticastCreate: Option<
        unsafe extern "C" fn(*mut CUmemcastObjectHandle, *const CUmemcastObjectProp) -> CUresult,
    >,
    pub cuMulticastAddDevice:
        Option<unsafe extern "C" fn(CUmemcastObjectHandle, CUdevice) -> CUresult>,
    pub cuMulticastBindMem: Option<
        unsafe extern "C" fn(
            CUmemcastObjectHandle,
            usize,
            CUmemGenericAllocationHandle,
            usize,
            usize,
            u64,
        ) -> CUresult,
    >,
    pub cuMulticastBindAddr: Option<
        unsafe extern "C" fn(CUmemcastObjectHandle, usize, CUdeviceptr, usize, u64) -> CUresult,
    >,
    pub cuMulticastUnbind:
        Option<unsafe extern "C" fn(CUmemcastObjectHandle, CUdevice, usize, usize) -> CUresult>,
    pub cuMulticastGetGranularity:
        Option<unsafe extern "C" fn(*mut usize, *const CUmemcastObjectProp, u32) -> CUresult>,

    /// Green contexts. CUDA 12.4+.
    pub cuGreenCtxCreate:
        Option<unsafe extern "C" fn(*mut CUgreenCtx, CUdevResource, CUdevice, u32) -> CUresult>,
    pub cuGreenCtxDestroy: Option<unsafe extern "C" fn(CUgreenCtx) -> CUresult>,
    pub cuGreenCtxRecordEvent: Option<unsafe extern "C" fn(CUgreenCtx, CUevent) -> CUresult>,
    pub cuCtxFromGreenCtx: Option<unsafe extern "C" fn(*mut CUcontext, CUgreenCtx) -> CUresult>,
    pub cuDeviceGetDevResource:
        Option<unsafe extern "C" fn(CUdevice, *mut CUdevResource, u32) -> CUresult>,
    pub cuDevResourceGenerateDesc:
        Option<unsafe extern "C" fn(*mut CUdevResource, *mut CUdevResource, u32) -> CUresult>,
    pub cuStreamCreateFromGreenCtx:
        Option<unsafe extern "C" fn(*mut CUstream, CUgreenCtx, u32) -> CUresult>,

    /// Graph conditional nodes. CUDA 12.4+.
    pub cuGraphConditionalHandleCreate: Option<
        unsafe extern "C" fn(
            *mut CUgraphConditionalHandle,
            CUgraph,
            CUcontext,
            u32,
            u32,
        ) -> CUresult,
    >,
    pub cuGraphAddNode: Option<
        unsafe extern "C" fn(
            *mut CUgraphNode,
            CUgraph,
            *const CUgraphNode,
            usize,
            *mut c_void,
        ) -> CUresult,
    >,

    // ── P2P attributes, PCI identity, peer disable (CUDA <= 8, always present) ──
    /// `cuDeviceGetP2PAttribute(int*, CUdevice_P2PAttribute, CUdevice src, CUdevice dst)`.
    pub cuDeviceGetP2PAttribute:
        unsafe extern "C" fn(*mut c_int, CUdevice_P2PAttribute, CUdevice, CUdevice) -> CUresult,
    /// `cuCtxDisablePeerAccess(CUcontext peer)`.
    pub cuCtxDisablePeerAccess: unsafe extern "C" fn(CUcontext) -> CUresult,
    /// `cuDeviceGetPCIBusId(char*, int len, CUdevice)`.
    pub cuDeviceGetPCIBusId: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    /// `cuDeviceGetByPCIBusId(CUdevice*, const char*)`.
    pub cuDeviceGetByPCIBusId: unsafe extern "C" fn(*mut CUdevice, *const c_char) -> CUresult,

    // ── pointer attributes ──
    /// `cuPointerGetAttribute(void* data, CUpointer_attribute, CUdeviceptr)`.
    pub cuPointerGetAttribute:
        unsafe extern "C" fn(*mut c_void, CUpointer_attribute, CUdeviceptr) -> CUresult,
    /// `cuPointerSetAttribute(const void* value, CUpointer_attribute, CUdeviceptr)`.
    pub cuPointerSetAttribute:
        unsafe extern "C" fn(*const c_void, CUpointer_attribute, CUdeviceptr) -> CUresult,

    // ── managed memory ──
    /// `cuMemAllocManaged(CUdeviceptr*, size_t, unsigned int flags)`.
    pub cuMemAllocManaged: unsafe extern "C" fn(*mut CUdeviceptr, usize, c_uint) -> CUresult,
    /// `cuMemRangeGetAttribute(void* data, size_t dataSize, attr, CUdeviceptr, size_t count)`.
    pub cuMemRangeGetAttribute: unsafe extern "C" fn(
        *mut c_void,
        usize,
        CUmem_range_attribute,
        CUdeviceptr,
        usize,
    ) -> CUresult,
    /// `cuMemAdvise_v2(CUdeviceptr, size_t, CUmem_advise, CUmemLocation)` —
    /// `cuMemAdvise` is `#define`d to this. CUDA 12.2+.
    pub cuMemAdvise_v2:
        Option<unsafe extern "C" fn(CUdeviceptr, usize, CUmem_advise, CUmemLocation) -> CUresult>,
    /// `cuMemPrefetchAsync_v2(CUdeviceptr, size_t, CUmemLocation, unsigned int flags, CUstream)`
    /// — `cuMemPrefetchAsync` is `#define`d to this. CUDA 12.2+.
    pub cuMemPrefetchAsync_v2: Option<
        unsafe extern "C" fn(CUdeviceptr, usize, CUmemLocation, c_uint, CUstream) -> CUresult,
    >,

    // ── context limits / persisting L2 / stream attributes ──
    /// `cuCtxSetLimit(CUlimit, size_t)`.
    pub cuCtxSetLimit: unsafe extern "C" fn(CUlimit, usize) -> CUresult,
    /// `cuCtxGetLimit(size_t*, CUlimit)`.
    pub cuCtxGetLimit: unsafe extern "C" fn(*mut usize, CUlimit) -> CUresult,
    /// `cuCtxResetPersistingL2Cache(void)`. CUDA 11.0+.
    pub cuCtxResetPersistingL2Cache: Option<unsafe extern "C" fn() -> CUresult>,
    /// `cuStreamGetAttribute(CUstream, CUstreamAttrID, CUstreamAttrValue*)`. CUDA 11.0+.
    pub cuStreamGetAttribute:
        Option<unsafe extern "C" fn(CUstream, CUstreamAttrID, *mut CUstreamAttrValue) -> CUresult>,
    /// `cuStreamSetAttribute(CUstream, CUstreamAttrID, const CUstreamAttrValue*)`. CUDA 11.0+.
    pub cuStreamSetAttribute: Option<
        unsafe extern "C" fn(CUstream, CUstreamAttrID, *const CUstreamAttrValue) -> CUresult,
    >,

    // ── legacy CUDA IPC (Linux only; the Windows driver reports NOT_SUPPORTED) ──
    /// `cuIpcGetMemHandle(CUipcMemHandle*, CUdeviceptr)`.
    pub cuIpcGetMemHandle:
        Option<unsafe extern "C" fn(*mut CUipcMemHandle, CUdeviceptr) -> CUresult>,
    /// `cuIpcOpenMemHandle_v2(CUdeviceptr*, CUipcMemHandle, unsigned int)` —
    /// `cuIpcOpenMemHandle` is `#define`d to this.
    pub cuIpcOpenMemHandle_v2:
        Option<unsafe extern "C" fn(*mut CUdeviceptr, CUipcMemHandle, c_uint) -> CUresult>,
    /// `cuIpcCloseMemHandle(CUdeviceptr)`.
    pub cuIpcCloseMemHandle: Option<unsafe extern "C" fn(CUdeviceptr) -> CUresult>,
    /// `cuIpcGetEventHandle(CUipcEventHandle*, CUevent)`.
    pub cuIpcGetEventHandle:
        Option<unsafe extern "C" fn(*mut CUipcEventHandle, CUevent) -> CUresult>,
    /// `cuIpcOpenEventHandle(CUevent*, CUipcEventHandle)`.
    pub cuIpcOpenEventHandle:
        Option<unsafe extern "C" fn(*mut CUevent, CUipcEventHandle) -> CUresult>,

    // ── VMM shareable handles (CUDA 10.2+) ──
    /// `cuMemExportToShareableHandle(void* out, CUmemGenericAllocationHandle,
    /// CUmemAllocationHandleType, unsigned long long flags)`.
    pub cuMemExportToShareableHandle: Option<
        unsafe extern "C" fn(
            *mut c_void,
            CUmemGenericAllocationHandle,
            CUmemAllocationHandleType,
            u64,
        ) -> CUresult,
    >,
    /// `cuMemImportFromShareableHandle(CUmemGenericAllocationHandle*, void* osHandle,
    /// CUmemAllocationHandleType)`.
    pub cuMemImportFromShareableHandle: Option<
        unsafe extern "C" fn(
            *mut CUmemGenericAllocationHandle,
            *mut c_void,
            CUmemAllocationHandleType,
        ) -> CUresult,
    >,
    /// `cuMemRetainAllocationHandle(CUmemGenericAllocationHandle*, void* addr)`.
    pub cuMemRetainAllocationHandle:
        Option<unsafe extern "C" fn(*mut CUmemGenericAllocationHandle, *mut c_void) -> CUresult>,
    /// `cuMemGetAccess(unsigned long long* flags, const CUmemLocation*, CUdeviceptr)`.
    pub cuMemGetAccess:
        Option<unsafe extern "C" fn(*mut u64, *const CUmemLocation, CUdeviceptr) -> CUresult>,

    // ── dma-buf / GPUDirect RDMA ──
    /// `cuMemGetHandleForAddressRange(void* handle, CUdeviceptr, size_t,
    /// CUmemRangeHandleType, unsigned long long flags)`. CUDA 11.7+.
    pub cuMemGetHandleForAddressRange: Option<
        unsafe extern "C" fn(
            *mut c_void,
            CUdeviceptr,
            usize,
            CUmemRangeHandleType,
            u64,
        ) -> CUresult,
    >,
    /// `cuFlushGPUDirectRDMAWrites(target, scope)`. CUDA 11.3+.
    pub cuFlushGPUDirectRDMAWrites: Option<
        unsafe extern "C" fn(
            CUflushGPUDirectRDMAWritesTarget,
            CUflushGPUDirectRDMAWritesScope,
        ) -> CUresult,
    >,
}

/// `CUmulticastObjectProp` — parameters for a multicast team. Placed here
/// because the pointer-type appears in [`DriverFns`] fields.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUmemcastObjectProp {
    pub num_devices: u32,
    pub size: usize,
    pub handle_types: u64, // bitfield of CUmemAllocationHandleType
    pub flags: u64,
}

fn load_library() -> LoaderResult<Library> {
    try_load(&[
        "libcuda.so.1",
        "libcuda.so",
        "nvcuda.dll",
        "/usr/lib/wsl/lib/libcuda.so.1",
    ])
}

fn load_fns(lib: &Library) -> LoaderResult<DriverFns> {
    macro_rules! g {
        ($sym:ident) => {
            sym(lib, "libcuda", stringify!($sym))?
        };
    }
    // Some driver versions (notably the Windows nvcuda.dll) export the
    // context-scoped alias `cuCtxGetStreamPriorityRange` instead of, or in
    // addition to, `cuStreamGetPriorityRange`. Signatures are identical. Fall
    // back to the alias so we work on both.
    let cu_stream_get_priority_range: unsafe extern "C" fn(*mut c_int, *mut c_int) -> CUresult =
        match unsafe { crate::loader::sym_opt(lib, "cuStreamGetPriorityRange") } {
            Some(f) => f,
            None => unsafe { sym(lib, "libcuda", "cuCtxGetStreamPriorityRange")? },
        };
    unsafe {
        Ok(DriverFns {
            cuInit: g!(cuInit),
            cuDriverGetVersion: g!(cuDriverGetVersion),
            cuDeviceGetCount: g!(cuDeviceGetCount),
            cuDeviceGet: g!(cuDeviceGet),
            cuDeviceGetName: g!(cuDeviceGetName),
            cuDeviceGetAttribute: g!(cuDeviceGetAttribute),
            cuDeviceTotalMem_v2: g!(cuDeviceTotalMem_v2),
            cuDeviceCanAccessPeer: g!(cuDeviceCanAccessPeer),
            cuDeviceGetUuid_v2: g!(cuDeviceGetUuid_v2),
            cuDevicePrimaryCtxRetain: g!(cuDevicePrimaryCtxRetain),
            cuDevicePrimaryCtxRelease_v2: g!(cuDevicePrimaryCtxRelease_v2),
            cuCtxSetCurrent: g!(cuCtxSetCurrent),
            cuCtxGetCurrent: g!(cuCtxGetCurrent),
            cuCtxPushCurrent_v2: g!(cuCtxPushCurrent_v2),
            cuCtxPopCurrent_v2: g!(cuCtxPopCurrent_v2),
            cuCtxSynchronize: g!(cuCtxSynchronize),
            cuCtxEnablePeerAccess: g!(cuCtxEnablePeerAccess),
            cuStreamCreate: g!(cuStreamCreate),
            cuStreamCreateWithPriority: g!(cuStreamCreateWithPriority),
            cuStreamDestroy_v2: g!(cuStreamDestroy_v2),
            cuStreamSynchronize: g!(cuStreamSynchronize),
            cuStreamQuery: g!(cuStreamQuery),
            cuStreamWaitEvent: g!(cuStreamWaitEvent),
            cuStreamGetPriorityRange: cu_stream_get_priority_range,
            cuEventCreate: g!(cuEventCreate),
            cuEventDestroy_v2: g!(cuEventDestroy_v2),
            cuEventRecord: g!(cuEventRecord),
            cuEventSynchronize: g!(cuEventSynchronize),
            cuEventElapsedTime: g!(cuEventElapsedTime),
            cuMemAlloc_v2: g!(cuMemAlloc_v2),
            cuMemAllocAsync: g!(cuMemAllocAsync),
            cuMemFree_v2: g!(cuMemFree_v2),
            cuMemFreeAsync: g!(cuMemFreeAsync),
            cuMemGetInfo_v2: g!(cuMemGetInfo_v2),
            cuMemsetD8Async: g!(cuMemsetD8Async),
            cuMemcpyHtoDAsync_v2: g!(cuMemcpyHtoDAsync_v2),
            cuMemcpyDtoHAsync_v2: g!(cuMemcpyDtoHAsync_v2),
            cuMemcpyHtoD_v2: g!(cuMemcpyHtoD_v2),
            cuMemcpyDtoH_v2: g!(cuMemcpyDtoH_v2),
            cuMemcpyDtoDAsync_v2: g!(cuMemcpyDtoDAsync_v2),
            cuMemcpyPeerAsync: g!(cuMemcpyPeerAsync),
            cuMemHostAlloc: g!(cuMemHostAlloc),
            cuMemFreeHost: g!(cuMemFreeHost),
            cuMemHostRegister_v2: g!(cuMemHostRegister_v2),
            cuMemHostUnregister: g!(cuMemHostUnregister),
            cuProfilerStart: g!(cuProfilerStart),
            cuProfilerStop: g!(cuProfilerStop),
            cuModuleLoadData: g!(cuModuleLoadData),
            cuModuleUnload: g!(cuModuleUnload),
            cuModuleGetFunction: g!(cuModuleGetFunction),
            cuModuleGetGlobal_v2: g!(cuModuleGetGlobal_v2),
            cuLaunchKernel: g!(cuLaunchKernel),
            cuLaunchCooperativeKernel: g!(cuLaunchCooperativeKernel),
            cuFuncGetAttribute: g!(cuFuncGetAttribute),
            cuFuncSetAttribute: g!(cuFuncSetAttribute),
            cuDeviceGetDefaultMemPool: g!(cuDeviceGetDefaultMemPool),
            cuMemPoolSetAttribute: g!(cuMemPoolSetAttribute),
            cuMemPoolGetAttribute: g!(cuMemPoolGetAttribute),
            cuMemPoolCreate: g!(cuMemPoolCreate),
            cuMemPoolDestroy: g!(cuMemPoolDestroy),
            cuMemAllocFromPoolAsync: g!(cuMemAllocFromPoolAsync),
            cuMemPoolTrimTo: g!(cuMemPoolTrimTo),
            cuOccupancyMaxActiveBlocksPerMultiprocessor: g!(
                cuOccupancyMaxActiveBlocksPerMultiprocessor
            ),
            cuStreamBeginCapture_v2: g!(cuStreamBeginCapture_v2),
            cuStreamEndCapture: g!(cuStreamEndCapture),
            cuStreamIsCapturing: g!(cuStreamIsCapturing),
            cuGraphDestroy: g!(cuGraphDestroy),
            cuGraphInstantiateWithFlags: g!(cuGraphInstantiateWithFlags),
            cuGraphExecDestroy: g!(cuGraphExecDestroy),
            cuGraphLaunch: g!(cuGraphLaunch),
            cuGraphExecUpdate_v2: g!(cuGraphExecUpdate_v2),
            cuGraphGetNodes: g!(cuGraphGetNodes),
            cuGraphNodeGetType: g!(cuGraphNodeGetType),

            cuMemCreate: crate::loader::sym_opt(lib, "cuMemCreate"),
            cuMemRelease: crate::loader::sym_opt(lib, "cuMemRelease"),
            cuMemAddressReserve: crate::loader::sym_opt(lib, "cuMemAddressReserve"),
            cuMemAddressFree: crate::loader::sym_opt(lib, "cuMemAddressFree"),
            cuMemMap: crate::loader::sym_opt(lib, "cuMemMap"),
            cuMemUnmap: crate::loader::sym_opt(lib, "cuMemUnmap"),
            cuMemSetAccess: crate::loader::sym_opt(lib, "cuMemSetAccess"),
            cuMemGetAllocationGranularity: crate::loader::sym_opt(
                lib,
                "cuMemGetAllocationGranularity",
            ),

            cuMulticastCreate: crate::loader::sym_opt(lib, "cuMulticastCreate"),
            cuMulticastAddDevice: crate::loader::sym_opt(lib, "cuMulticastAddDevice"),
            cuMulticastBindMem: crate::loader::sym_opt(lib, "cuMulticastBindMem"),
            cuMulticastBindAddr: crate::loader::sym_opt(lib, "cuMulticastBindAddr"),
            cuMulticastUnbind: crate::loader::sym_opt(lib, "cuMulticastUnbind"),
            cuMulticastGetGranularity: crate::loader::sym_opt(lib, "cuMulticastGetGranularity"),

            cuGreenCtxCreate: crate::loader::sym_opt(lib, "cuGreenCtxCreate"),
            cuGreenCtxDestroy: crate::loader::sym_opt(lib, "cuGreenCtxDestroy"),
            cuGreenCtxRecordEvent: crate::loader::sym_opt(lib, "cuGreenCtxRecordEvent"),
            cuCtxFromGreenCtx: crate::loader::sym_opt(lib, "cuCtxFromGreenCtx"),
            cuDeviceGetDevResource: crate::loader::sym_opt(lib, "cuDeviceGetDevResource"),
            cuDevResourceGenerateDesc: crate::loader::sym_opt(lib, "cuDevResourceGenerateDesc"),
            cuStreamCreateFromGreenCtx: crate::loader::sym_opt(lib, "cuStreamCreateFromGreenCtx"),

            cuGraphConditionalHandleCreate: crate::loader::sym_opt(
                lib,
                "cuGraphConditionalHandleCreate",
            ),
            cuGraphAddNode: crate::loader::sym_opt(lib, "cuGraphAddNode"),

            cuDeviceGetP2PAttribute: g!(cuDeviceGetP2PAttribute),
            cuCtxDisablePeerAccess: g!(cuCtxDisablePeerAccess),
            cuDeviceGetPCIBusId: g!(cuDeviceGetPCIBusId),
            cuDeviceGetByPCIBusId: g!(cuDeviceGetByPCIBusId),
            cuPointerGetAttribute: g!(cuPointerGetAttribute),
            cuPointerSetAttribute: g!(cuPointerSetAttribute),
            cuMemAllocManaged: g!(cuMemAllocManaged),
            cuMemRangeGetAttribute: g!(cuMemRangeGetAttribute),
            cuMemAdvise_v2: crate::loader::sym_opt(lib, "cuMemAdvise_v2"),
            cuMemPrefetchAsync_v2: crate::loader::sym_opt(lib, "cuMemPrefetchAsync_v2"),
            cuCtxSetLimit: g!(cuCtxSetLimit),
            cuCtxGetLimit: g!(cuCtxGetLimit),
            cuCtxResetPersistingL2Cache: crate::loader::sym_opt(lib, "cuCtxResetPersistingL2Cache"),
            cuStreamGetAttribute: crate::loader::sym_opt(lib, "cuStreamGetAttribute"),
            cuStreamSetAttribute: crate::loader::sym_opt(lib, "cuStreamSetAttribute"),
            cuIpcGetMemHandle: crate::loader::sym_opt(lib, "cuIpcGetMemHandle"),
            cuIpcOpenMemHandle_v2: crate::loader::sym_opt(lib, "cuIpcOpenMemHandle_v2"),
            cuIpcCloseMemHandle: crate::loader::sym_opt(lib, "cuIpcCloseMemHandle"),
            cuIpcGetEventHandle: crate::loader::sym_opt(lib, "cuIpcGetEventHandle"),
            cuIpcOpenEventHandle: crate::loader::sym_opt(lib, "cuIpcOpenEventHandle"),
            cuMemExportToShareableHandle: crate::loader::sym_opt(
                lib,
                "cuMemExportToShareableHandle",
            ),
            cuMemImportFromShareableHandle: crate::loader::sym_opt(
                lib,
                "cuMemImportFromShareableHandle",
            ),
            cuMemRetainAllocationHandle: crate::loader::sym_opt(lib, "cuMemRetainAllocationHandle"),
            cuMemGetAccess: crate::loader::sym_opt(lib, "cuMemGetAccess"),
            cuMemGetHandleForAddressRange: crate::loader::sym_opt(
                lib,
                "cuMemGetHandleForAddressRange",
            ),
            cuFlushGPUDirectRDMAWrites: crate::loader::sym_opt(lib, "cuFlushGPUDirectRDMAWrites"),
        })
    }
}

static LIB: OnceLock<Library> = OnceLock::new();

static FNS: LazyLock<Result<DriverFns, LoadError>> = LazyLock::new(|| {
    let lib = load_library()?;
    let stored = LIB.get_or_init(|| lib);
    load_fns(stored)
});

static INIT_DONE: OnceLock<CUresult> = OnceLock::new();

/// Hot-path cache. After the first successful `fns()` call this holds a
/// non-null pointer to the function table; subsequent calls become a single
/// relaxed atomic load + null check, avoiding two `OnceLock` acquires per
/// driver call (~30–50 ns saved on every wrapped op).
static FNS_HOT: AtomicPtr<DriverFns> = AtomicPtr::new(std::ptr::null_mut());

/// Resolve the driver function table. First call performs a `cuInit(0)`.
#[inline]
pub fn fns() -> Result<&'static DriverFns, &'static LoadError> {
    // Fast path: pointer cached, library loaded, cuInit done. Acquire pairs
    // with the Release store in `fns_slow` so we observe a fully-initialised
    // `DriverFns` on weak-memory targets (ARM / Apple Silicon).
    let cached = FNS_HOT.load(Ordering::Acquire);
    if !cached.is_null() {
        // SAFETY: only ever set to a `&'static DriverFns` reference below,
        // and never cleared, so the pointer is valid for 'static.
        return Ok(unsafe { &*cached });
    }
    fns_slow()
}

#[cold]
#[inline(never)]
fn fns_slow() -> Result<&'static DriverFns, &'static LoadError> {
    let f = FNS.as_ref()?;
    INIT_DONE.get_or_init(|| unsafe { (f.cuInit)(0) });
    // Publish the static pointer for the hot path. `Release` so that the
    // OnceLock writes happen-before the pointer becomes observable.
    FNS_HOT.store(f as *const _ as *mut _, Ordering::Release);
    Ok(f)
}

/// Library is present and `cuInit(0)` returned `Success`. Useful as a
/// `Backend::is_available` probe.
pub fn is_available() -> bool {
    match fns() {
        Ok(_) => INIT_DONE.get().is_some_and(|r| r.is_ok()),
        Err(_) => false,
    }
}

// ── convenience wrappers so call sites read cleanly ─────────────────────────

/// Assert `CUresult::Success`, returning the `CUresult` on failure.
#[inline]
pub fn check(r: CUresult) -> Result<(), CUresult> {
    r.ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn result_enum_roundtrips_known_codes() {
        assert_eq!(CUresult::from_raw(0), CUresult::Success);
        assert_eq!(CUresult::from_raw(700), CUresult::IllegalAddress);
        assert_eq!(CUresult::from_raw(719), CUresult::LaunchFailed);
        assert_eq!(CUresult::from_raw(12345).raw(), 12345);
        assert_eq!(CUresult::from_raw(12345).name(), None);
    }

    #[test]
    fn handles_are_zero_sized_newtypes() {
        assert_eq!(
            std::mem::size_of::<CUcontext>(),
            std::mem::size_of::<*mut ()>()
        );
        assert_eq!(
            std::mem::size_of::<CUstream>(),
            std::mem::size_of::<*mut ()>()
        );
    }

    #[test]
    fn result_ok_is_false_for_errors() {
        assert!(CUresult::Success.is_ok());
        assert!(!CUresult::OutOfMemory.is_ok());
    }
}

#[cfg(test)]
mod mem_pool_props_layout {
    use super::CUmemPoolProps;

    #[test]
    fn matches_header_size() {
        assert_eq!(std::mem::size_of::<CUmemPoolProps>(), 88);
        assert_eq!(std::mem::offset_of!(CUmemPoolProps, max_size), 24);
        assert_eq!(std::mem::offset_of!(CUmemPoolProps, usage), 32);
    }

    /// `CU_MEMPOOL_ATTR_*` values from the CUDA header. These were once
    /// shifted by three, so `ReleaseThreshold` silently set
    /// `REUSE_FOLLOW_EVENT_DEPENDENCIES` instead.
    #[test]
    fn pool_attribute_values_match_header() {
        use super::CUmemPool_attribute as A;
        assert_eq!(A::ReuseFollowEventDependencies as u32, 1);
        assert_eq!(A::ReuseAllowOpportunistic as u32, 2);
        assert_eq!(A::ReuseAllowInternalDependencies as u32, 3);
        assert_eq!(A::ReleaseThreshold as u32, 4);
        assert_eq!(A::ReservedMemCurrent as u32, 5);
        assert_eq!(A::ReservedMemHigh as u32, 6);
        assert_eq!(A::UsedMemCurrent as u32, 7);
        assert_eq!(A::UsedMemHigh as u32, 8);
    }
}
