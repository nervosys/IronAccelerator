//! NVML — NVIDIA Management Library (`libnvidia-ml` / `nvml.dll`).
//!
//! Targets the NVML 13.5 header (`NVML_API_VERSION` 13). NVML ships with the
//! display driver, not the CUDA Toolkit, so it is present wherever the stock
//! driver is installed. Every value below is copied from `nvml.h`; where the
//! header `#define`s an unversioned name to a versioned symbol (`nvmlInit` →
//! `nvmlInit_v2`, `nvmlDeviceGetPciInfo` → `nvmlDeviceGetPciInfo_v3`, …) the
//! field is named after — and resolves — the versioned symbol.
//!
//! Only init/shutdown, device enumeration, `nvmlDeviceGetName` and
//! `nvmlErrorString` are required; every other entry point is optional, so an
//! older driver that lacks one still loads and the safe layer reports the
//! missing symbol as "not supported".

use crate::loader::{sym, sym_opt, try_load, LoadError};
use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void};
use std::sync::{LazyLock, OnceLock};

// ─── Versioning ─────────────────────────────────────────────────────────────

pub const NVML_API_VERSION: u32 = 13;

/// `NVML_STRUCT_VERSION(data, ver)`:
/// `(unsigned int)(sizeof(nvml##data##_v##ver##_t) | (ver << 24U))`.
pub const fn NVML_STRUCT_VERSION(size_of_struct: usize, ver: u32) -> u32 {
    (size_of_struct as u32) | (ver << 24)
}

// ─── Handles ────────────────────────────────────────────────────────────────

/// `typedef struct nvmlDevice_st* nvmlDevice_t;`
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct nvmlDevice_t(pub *mut c_void);
unsafe impl Send for nvmlDevice_t {}
unsafe impl Sync for nvmlDevice_t {}

impl Default for nvmlDevice_t {
    fn default() -> Self {
        Self(std::ptr::null_mut())
    }
}

// ─── Constants ──────────────────────────────────────────────────────────────

/// `NVML_VALUE_NOT_AVAILABLE (-1)`, as it appears in an `unsigned long long`
/// field (e.g. `nvmlProcessInfo_t::usedGpuMemory`).
pub const NVML_VALUE_NOT_AVAILABLE_ULL: u64 = (-1i64) as u64;
/// `NVML_VALUE_NOT_AVAILABLE (-1)`, as it appears in an `unsigned int` field.
pub const NVML_VALUE_NOT_AVAILABLE_UINT: u32 = (-1i32) as u32;

pub const NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE: usize = 32;
pub const NVML_DEVICE_PCI_BUS_ID_BUFFER_V2_SIZE: usize = 16;
pub const NVML_DEVICE_UUID_BUFFER_SIZE: usize = 80;
pub const NVML_DEVICE_UUID_V2_BUFFER_SIZE: usize = 96;
pub const NVML_DEVICE_PART_NUMBER_BUFFER_SIZE: usize = 80;
pub const NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE: usize = 80;
pub const NVML_SYSTEM_NVML_VERSION_BUFFER_SIZE: usize = 80;
pub const NVML_DEVICE_NAME_BUFFER_SIZE: usize = 64;
pub const NVML_DEVICE_NAME_V2_BUFFER_SIZE: usize = 96;
pub const NVML_DEVICE_SERIAL_BUFFER_SIZE: usize = 30;
pub const NVML_DEVICE_VBIOS_VERSION_BUFFER_SIZE: usize = 32;

pub const NVML_NVLINK_MAX_LINKS: u32 = 36;

pub const NVML_DEVICE_MIG_DISABLE: u32 = 0x0;
pub const NVML_DEVICE_MIG_ENABLE: u32 = 0x1;

/// `nvmlClockLimitId_t` — symbolic arguments accepted by
/// `nvmlDeviceSetGpuLockedClocks` in place of MHz values.
pub const NVML_CLOCK_LIMIT_ID_RANGE_START: u32 = 0xffff_ff00;
pub const NVML_CLOCK_LIMIT_ID_TDP: u32 = NVML_CLOCK_LIMIT_ID_RANGE_START + 1;
pub const NVML_CLOCK_LIMIT_ID_UNLIMITED: u32 = NVML_CLOCK_LIMIT_ID_RANGE_START + 2;

// Clock event reasons (bitmask returned by
// `nvmlDeviceGetCurrentClocksEventReasons`). The header names three of the
// bits only under the older `nvmlClocksThrottleReason*` spelling.
pub const nvmlClocksEventReasonGpuIdle: u64 = 0x0000_0000_0000_0001;
pub const nvmlClocksEventReasonApplicationsClocksSetting: u64 = 0x0000_0000_0000_0002;
pub const nvmlClocksEventReasonSwPowerCap: u64 = 0x0000_0000_0000_0004;
pub const nvmlClocksThrottleReasonHwSlowdown: u64 = 0x0000_0000_0000_0008;
pub const nvmlClocksEventReasonSyncBoost: u64 = 0x0000_0000_0000_0010;
pub const nvmlClocksEventReasonSwThermalSlowdown: u64 = 0x0000_0000_0000_0020;
pub const nvmlClocksThrottleReasonHwThermalSlowdown: u64 = 0x0000_0000_0000_0040;
pub const nvmlClocksThrottleReasonHwPowerBrakeSlowdown: u64 = 0x0000_0000_0000_0080;
pub const nvmlClocksEventReasonDisplayClockSetting: u64 = 0x0000_0000_0000_0100;
pub const nvmlClocksEventReasonBoardLimit: u64 = 0x0000_0000_0000_0200;
pub const nvmlClocksEventReasonReliability: u64 = 0x0000_0000_0000_0400;
pub const nvmlClocksEventReasonNone: u64 = 0x0000_0000_0000_0000;
pub const nvmlClocksEventReasonAll: u64 = nvmlClocksEventReasonNone
    | nvmlClocksEventReasonGpuIdle
    | nvmlClocksEventReasonApplicationsClocksSetting
    | nvmlClocksEventReasonSwPowerCap
    | nvmlClocksThrottleReasonHwSlowdown
    | nvmlClocksEventReasonSyncBoost
    | nvmlClocksEventReasonSwThermalSlowdown
    | nvmlClocksThrottleReasonHwThermalSlowdown
    | nvmlClocksThrottleReasonHwPowerBrakeSlowdown
    | nvmlClocksEventReasonDisplayClockSetting
    | nvmlClocksEventReasonBoardLimit
    | nvmlClocksEventReasonReliability;

// ─── Codes NVML writes (u32 newtypes) ───────────────────────────────────────

ffi_code! {
    /// `nvmlReturn_t`.
    pub struct nvmlReturn_t {
        Success = 0,
        ErrorUninitialized = 1,
        ErrorInvalidArgument = 2,
        ErrorNotSupported = 3,
        ErrorNoPermission = 4,
        ErrorAlreadyInitialized = 5,
        ErrorNotFound = 6,
        ErrorInsufficientSize = 7,
        ErrorInsufficientPower = 8,
        ErrorDriverNotLoaded = 9,
        ErrorTimeout = 10,
        ErrorIrqIssue = 11,
        ErrorLibraryNotFound = 12,
        ErrorFunctionNotFound = 13,
        ErrorCorruptedInforom = 14,
        ErrorGpuIsLost = 15,
        ErrorResetRequired = 16,
        ErrorOperatingSystem = 17,
        ErrorLibRmVersionMismatch = 18,
        ErrorInUse = 19,
        ErrorMemory = 20,
        ErrorNoData = 21,
        ErrorVgpuEccNotSupported = 22,
        ErrorInsufficientResources = 23,
        ErrorFreqNotSupported = 24,
        ErrorArgumentVersionMismatch = 25,
        ErrorDeprecated = 26,
        ErrorNotReady = 27,
        ErrorGpuNotFound = 28,
        ErrorInvalidState = 29,
        ErrorResetTypeNotSupported = 30,
        ErrorUnknown = 999,
    }
}

impl nvmlReturn_t {
    pub fn ok(self) -> Result<(), Self> {
        if self == Self::Success {
            Ok(())
        } else {
            Err(self)
        }
    }
    pub fn is_ok(self) -> bool {
        self == Self::Success
    }
}

ffi_code! {
    /// `nvmlEnableState_t`.
    pub struct nvmlEnableState_t {
        FeatureDisabled = 0,
        FeatureEnabled = 1,
    }
}

ffi_code! {
    /// `nvmlPstates_t`.
    pub struct nvmlPstates_t {
        Pstate0 = 0,
        Pstate1 = 1,
        Pstate2 = 2,
        Pstate3 = 3,
        Pstate4 = 4,
        Pstate5 = 5,
        Pstate6 = 6,
        Pstate7 = 7,
        Pstate8 = 8,
        Pstate9 = 9,
        Pstate10 = 10,
        Pstate11 = 11,
        Pstate12 = 12,
        Pstate13 = 13,
        Pstate14 = 14,
        Pstate15 = 15,
        PstateUnknown = 32,
    }
}

ffi_code! {
    /// `nvmlGpuP2PStatus_t`. `NVML_P2P_STATUS_CHIPSET_NOT_SUPPORED` (sic) is
    /// the header's original spelling of `ChipsetNotSupported`.
    pub struct nvmlGpuP2PStatus_t {
        Ok = 0,
        ChipsetNotSupported = 1,
        GpuNotSupported = 2,
        IohTopologyNotSupported = 3,
        DisabledByRegkey = 4,
        NotSupported = 5,
        Unknown = 6,
    }
}

ffi_code! {
    /// `nvmlGpuTopologyLevel_t` (`enum nvmlGpuLevel_enum`), the path between
    /// two GPUs as `nvmlDeviceGetTopologyCommonAncestor` writes it. The values
    /// are spaced by 10 in the header; `NVML_TOPOLOGY_CPU` is the older name
    /// of `Node`.
    pub struct nvmlGpuTopologyLevel_t {
        Internal = 0,
        Single = 10,
        Multiple = 20,
        HostBridge = 30,
        Node = 40,
        System = 50,
    }
}

impl nvmlGpuTopologyLevel_t {
    /// `#define NVML_TOPOLOGY_CPU NVML_TOPOLOGY_NODE`.
    pub const Cpu: Self = Self::Node;
}

ffi_code! {
    /// `nvmlComputeMode_t`.
    pub struct nvmlComputeMode_t {
        Default = 0,
        ExclusiveThread = 1,
        Prohibited = 2,
        ExclusiveProcess = 3,
    }
}

ffi_code! {
    /// `nvmlTemperatureSensors_t`. A field of the in/out `nvmlTemperature_v1_t`,
    /// so modelled as a code rather than an input-only enum.
    pub struct nvmlTemperatureSensors_t {
        Gpu = 0,
        GpuMax = 1,
    }
}

// ─── Enums Rust only passes in ──────────────────────────────────────────────

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum nvmlClockType_t {
    Graphics = 0,
    Sm = 1,
    Mem = 2,
    Video = 3,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum nvmlClockId_t {
    Current = 0,
    AppClockTarget = 1,
    AppClockDefault = 2,
    CustomerBoostMax = 3,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum nvmlTemperatureThresholds_t {
    Shutdown = 0,
    Slowdown = 1,
    MemMax = 2,
    GpuMax = 3,
    AcousticMin = 4,
    AcousticCurr = 5,
    AcousticMax = 6,
    GpsCurr = 7,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum nvmlMemoryErrorType_t {
    Corrected = 0,
    Uncorrected = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum nvmlEccCounterType_t {
    VolatileEcc = 0,
    AggregateEcc = 1,
}

/// `nvmlMemoryLocation_t`. The header gives `NVML_MEMORY_LOCATION_DRAM` and
/// `NVML_MEMORY_LOCATION_DEVICE_MEMORY` the same value (2); the second is
/// the associated constant [`nvmlMemoryLocation_t::DeviceMemory`].
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum nvmlMemoryLocation_t {
    L1Cache = 0,
    L2Cache = 1,
    Dram = 2,
    RegisterFile = 3,
    TextureMemory = 4,
    TextureShm = 5,
    Cbu = 6,
    Sram = 7,
}

impl nvmlMemoryLocation_t {
    pub const DeviceMemory: Self = Self::Dram;
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum nvmlPcieUtilCounter_t {
    TxBytes = 0,
    RxBytes = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum nvmlNvLinkCapability_t {
    P2pSupported = 0,
    SysmemAccess = 1,
    P2pAtomics = 2,
    SysmemAtomics = 3,
    SliBridge = 4,
    Valid = 5,
}

/// `nvmlGpuP2PCapsIndex_t`. The deprecated `NVML_P2P_CAPS_INDEX_PROP` equals
/// `NVML_P2P_CAPS_INDEX_PCI` and is omitted.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum nvmlGpuP2PCapsIndex_t {
    Read = 0,
    Write = 1,
    Nvlink = 2,
    Atomics = 3,
    Pci = 4,
    Unknown = 5,
}

// ─── Structs ────────────────────────────────────────────────────────────────

/// `nvmlPciInfo_t` (`struct nvmlPciInfo_st`), as filled by
/// `nvmlDeviceGetPciInfo_v3` and `nvmlDeviceGetNvLinkRemotePciInfo_v2`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct nvmlPciInfo_t {
    pub busIdLegacy: [c_char; NVML_DEVICE_PCI_BUS_ID_BUFFER_V2_SIZE],
    pub domain: c_uint,
    pub bus: c_uint,
    pub device: c_uint,
    pub pciDeviceId: c_uint,
    pub pciSubSystemId: c_uint,
    pub busId: [c_char; NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE],
}

impl Default for nvmlPciInfo_t {
    fn default() -> Self {
        Self {
            busIdLegacy: [0; NVML_DEVICE_PCI_BUS_ID_BUFFER_V2_SIZE],
            domain: 0,
            bus: 0,
            device: 0,
            pciDeviceId: 0,
            pciSubSystemId: 0,
            busId: [0; NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE],
        }
    }
}

/// `nvmlUtilization_t`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct nvmlUtilization_t {
    pub gpu: c_uint,
    pub memory: c_uint,
}

/// `nvmlMemory_t` (v1, unversioned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct nvmlMemory_t {
    pub total: c_ulonglong,
    pub free: c_ulonglong,
    pub used: c_ulonglong,
}

/// `nvmlMemory_v2_t`. Set `version` to [`nvmlMemory_v2`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct nvmlMemory_v2_t {
    pub version: c_uint,
    pub total: c_ulonglong,
    pub reserved: c_ulonglong,
    pub free: c_ulonglong,
    pub used: c_ulonglong,
}

/// `#define nvmlMemory_v2 NVML_STRUCT_VERSION(Memory, 2)`.
pub const nvmlMemory_v2: u32 = NVML_STRUCT_VERSION(std::mem::size_of::<nvmlMemory_v2_t>(), 2);

/// `nvmlBAR1Memory_t`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct nvmlBAR1Memory_t {
    pub bar1Total: c_ulonglong,
    pub bar1Free: c_ulonglong,
    pub bar1Used: c_ulonglong,
}

/// `nvmlProcessInfo_t` (= `nvmlProcessInfo_v2_t`), as filled by
/// `nvmlDeviceGetComputeRunningProcesses_v3`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct nvmlProcessInfo_t {
    pub pid: c_uint,
    pub usedGpuMemory: c_ulonglong,
    pub gpuInstanceId: c_uint,
    pub computeInstanceId: c_uint,
}

/// `nvmlTemperature_v1_t` (= `nvmlTemperature_t`). Set `version` to
/// [`nvmlTemperature_v1`] and `sensorType` on input.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct nvmlTemperature_v1_t {
    pub version: c_uint,
    pub sensorType: nvmlTemperatureSensors_t,
    pub temperature: c_int,
}

/// `#define nvmlTemperature_v1 NVML_STRUCT_VERSION(Temperature, 1)`.
pub const nvmlTemperature_v1: u32 =
    NVML_STRUCT_VERSION(std::mem::size_of::<nvmlTemperature_v1_t>(), 1);

// ─── Function table ─────────────────────────────────────────────────────────

type Dev = nvmlDevice_t;
type R = nvmlReturn_t;

pub struct NvmlFns {
    // Required.
    pub nvmlInit_v2: unsafe extern "C" fn() -> R,
    pub nvmlShutdown: unsafe extern "C" fn() -> R,
    pub nvmlErrorString: unsafe extern "C" fn(R) -> *const c_char,
    pub nvmlDeviceGetCount_v2: unsafe extern "C" fn(*mut c_uint) -> R,
    pub nvmlDeviceGetHandleByIndex_v2: unsafe extern "C" fn(c_uint, *mut Dev) -> R,
    pub nvmlDeviceGetName: unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> R,

    // System.
    pub nvmlSystemGetDriverVersion: Option<unsafe extern "C" fn(*mut c_char, c_uint) -> R>,
    pub nvmlSystemGetNVMLVersion: Option<unsafe extern "C" fn(*mut c_char, c_uint) -> R>,
    pub nvmlSystemGetCudaDriverVersion_v2: Option<unsafe extern "C" fn(*mut c_int) -> R>,

    // Handles and identity.
    pub nvmlDeviceGetHandleByUUID: Option<unsafe extern "C" fn(*const c_char, *mut Dev) -> R>,
    pub nvmlDeviceGetHandleByPciBusId_v2:
        Option<unsafe extern "C" fn(*const c_char, *mut Dev) -> R>,
    pub nvmlDeviceGetIndex: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,
    pub nvmlDeviceGetUUID: Option<unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> R>,
    pub nvmlDeviceGetSerial: Option<unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> R>,
    pub nvmlDeviceGetBoardPartNumber: Option<unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> R>,
    pub nvmlDeviceGetVbiosVersion: Option<unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> R>,
    pub nvmlDeviceGetPciInfo_v3: Option<unsafe extern "C" fn(Dev, *mut nvmlPciInfo_t) -> R>,
    pub nvmlDeviceGetCudaComputeCapability:
        Option<unsafe extern "C" fn(Dev, *mut c_int, *mut c_int) -> R>,

    // Thermals.
    pub nvmlDeviceGetTemperatureV:
        Option<unsafe extern "C" fn(Dev, *mut nvmlTemperature_v1_t) -> R>,
    /// Deprecated in NVML 13.0; fallback for drivers without `GetTemperatureV`.
    pub nvmlDeviceGetTemperature:
        Option<unsafe extern "C" fn(Dev, nvmlTemperatureSensors_t, *mut c_uint) -> R>,
    pub nvmlDeviceGetTemperatureThreshold:
        Option<unsafe extern "C" fn(Dev, nvmlTemperatureThresholds_t, *mut c_uint) -> R>,
    pub nvmlDeviceGetNumFans: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,
    pub nvmlDeviceGetFanSpeed: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,
    pub nvmlDeviceGetFanSpeed_v2: Option<unsafe extern "C" fn(Dev, c_uint, *mut c_uint) -> R>,

    // Power.
    pub nvmlDeviceGetPowerUsage: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,
    pub nvmlDeviceGetPowerManagementLimit: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,
    pub nvmlDeviceGetPowerManagementLimitConstraints:
        Option<unsafe extern "C" fn(Dev, *mut c_uint, *mut c_uint) -> R>,
    pub nvmlDeviceGetPowerManagementDefaultLimit:
        Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,
    pub nvmlDeviceGetEnforcedPowerLimit: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,
    pub nvmlDeviceGetTotalEnergyConsumption:
        Option<unsafe extern "C" fn(Dev, *mut c_ulonglong) -> R>,
    pub nvmlDeviceGetPerformanceState: Option<unsafe extern "C" fn(Dev, *mut nvmlPstates_t) -> R>,

    // Clocks.
    pub nvmlDeviceGetClockInfo:
        Option<unsafe extern "C" fn(Dev, nvmlClockType_t, *mut c_uint) -> R>,
    pub nvmlDeviceGetMaxClockInfo:
        Option<unsafe extern "C" fn(Dev, nvmlClockType_t, *mut c_uint) -> R>,
    pub nvmlDeviceGetClock:
        Option<unsafe extern "C" fn(Dev, nvmlClockType_t, nvmlClockId_t, *mut c_uint) -> R>,
    /// Deprecated in NVML 13.0.
    pub nvmlDeviceGetApplicationsClock:
        Option<unsafe extern "C" fn(Dev, nvmlClockType_t, *mut c_uint) -> R>,
    /// Deprecated in NVML 13.0.
    pub nvmlDeviceGetDefaultApplicationsClock:
        Option<unsafe extern "C" fn(Dev, nvmlClockType_t, *mut c_uint) -> R>,
    pub nvmlDeviceGetCurrentClocksEventReasons:
        Option<unsafe extern "C" fn(Dev, *mut c_ulonglong) -> R>,
    pub nvmlDeviceGetSupportedClocksEventReasons:
        Option<unsafe extern "C" fn(Dev, *mut c_ulonglong) -> R>,

    // Utilization and memory.
    pub nvmlDeviceGetUtilizationRates:
        Option<unsafe extern "C" fn(Dev, *mut nvmlUtilization_t) -> R>,
    pub nvmlDeviceGetMemoryInfo: Option<unsafe extern "C" fn(Dev, *mut nvmlMemory_t) -> R>,
    pub nvmlDeviceGetMemoryInfo_v2: Option<unsafe extern "C" fn(Dev, *mut nvmlMemory_v2_t) -> R>,
    pub nvmlDeviceGetBAR1MemoryInfo: Option<unsafe extern "C" fn(Dev, *mut nvmlBAR1Memory_t) -> R>,

    // PCIe.
    pub nvmlDeviceGetCurrPcieLinkGeneration: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,
    pub nvmlDeviceGetCurrPcieLinkWidth: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,
    pub nvmlDeviceGetMaxPcieLinkGeneration: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,
    pub nvmlDeviceGetMaxPcieLinkWidth: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,
    pub nvmlDeviceGetPcieThroughput:
        Option<unsafe extern "C" fn(Dev, nvmlPcieUtilCounter_t, *mut c_uint) -> R>,
    pub nvmlDeviceGetPcieSpeed: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> R>,

    // ECC.
    pub nvmlDeviceGetEccMode:
        Option<unsafe extern "C" fn(Dev, *mut nvmlEnableState_t, *mut nvmlEnableState_t) -> R>,
    pub nvmlDeviceGetTotalEccErrors: Option<
        unsafe extern "C" fn(
            Dev,
            nvmlMemoryErrorType_t,
            nvmlEccCounterType_t,
            *mut c_ulonglong,
        ) -> R,
    >,
    pub nvmlDeviceGetMemoryErrorCounter: Option<
        unsafe extern "C" fn(
            Dev,
            nvmlMemoryErrorType_t,
            nvmlEccCounterType_t,
            nvmlMemoryLocation_t,
            *mut c_ulonglong,
        ) -> R,
    >,

    // NVLink and P2P.
    pub nvmlDeviceGetNvLinkState:
        Option<unsafe extern "C" fn(Dev, c_uint, *mut nvmlEnableState_t) -> R>,
    pub nvmlDeviceGetNvLinkVersion: Option<unsafe extern "C" fn(Dev, c_uint, *mut c_uint) -> R>,
    pub nvmlDeviceGetNvLinkRemotePciInfo_v2:
        Option<unsafe extern "C" fn(Dev, c_uint, *mut nvmlPciInfo_t) -> R>,
    pub nvmlDeviceGetNvLinkCapability:
        Option<unsafe extern "C" fn(Dev, c_uint, nvmlNvLinkCapability_t, *mut c_uint) -> R>,
    pub nvmlDeviceGetP2PStatus:
        Option<unsafe extern "C" fn(Dev, Dev, nvmlGpuP2PCapsIndex_t, *mut nvmlGpuP2PStatus_t) -> R>,
    /// Linux only, per the header.
    pub nvmlDeviceGetTopologyCommonAncestor:
        Option<unsafe extern "C" fn(Dev, Dev, *mut nvmlGpuTopologyLevel_t) -> R>,

    // Modes and processes.
    pub nvmlDeviceGetMigMode: Option<unsafe extern "C" fn(Dev, *mut c_uint, *mut c_uint) -> R>,
    pub nvmlDeviceGetComputeMode: Option<unsafe extern "C" fn(Dev, *mut nvmlComputeMode_t) -> R>,
    pub nvmlDeviceGetPersistenceMode:
        Option<unsafe extern "C" fn(Dev, *mut nvmlEnableState_t) -> R>,
    pub nvmlDeviceGetComputeRunningProcesses_v3:
        Option<unsafe extern "C" fn(Dev, *mut c_uint, *mut nvmlProcessInfo_t) -> R>,

    // Setters (root/admin).
    pub nvmlDeviceSetGpuLockedClocks: Option<unsafe extern "C" fn(Dev, c_uint, c_uint) -> R>,
    pub nvmlDeviceResetGpuLockedClocks: Option<unsafe extern "C" fn(Dev) -> R>,
    pub nvmlDeviceSetMemoryLockedClocks: Option<unsafe extern "C" fn(Dev, c_uint, c_uint) -> R>,
    pub nvmlDeviceResetMemoryLockedClocks: Option<unsafe extern "C" fn(Dev) -> R>,
    /// Deprecated in NVML 13.0.
    pub nvmlDeviceSetApplicationsClocks: Option<unsafe extern "C" fn(Dev, c_uint, c_uint) -> R>,
    /// Deprecated in NVML 13.0.
    pub nvmlDeviceResetApplicationsClocks: Option<unsafe extern "C" fn(Dev) -> R>,
    pub nvmlDeviceSetPowerManagementLimit: Option<unsafe extern "C" fn(Dev, c_uint) -> R>,
    pub nvmlDeviceSetEccMode: Option<unsafe extern "C" fn(Dev, nvmlEnableState_t) -> R>,
    pub nvmlDeviceSetPersistenceMode: Option<unsafe extern "C" fn(Dev, nvmlEnableState_t) -> R>,
    pub nvmlDeviceSetComputeMode: Option<unsafe extern "C" fn(Dev, nvmlComputeMode_t) -> R>,
}

fn candidates() -> &'static [&'static str] {
    &[
        "libnvidia-ml.so.1",
        "libnvidia-ml.so",
        "nvml.dll",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
    ]
}

static LIB: OnceLock<Library> = OnceLock::new();
static FNS: LazyLock<Result<NvmlFns, LoadError>> = LazyLock::new(|| {
    let lib = try_load(candidates())?;
    let lib = LIB.get_or_init(|| lib);
    macro_rules! opt {
        ($name:ident) => {
            sym_opt(lib, stringify!($name))
        };
    }
    unsafe {
        Ok(NvmlFns {
            nvmlInit_v2: sym(lib, "nvml", "nvmlInit_v2")?,
            nvmlShutdown: sym(lib, "nvml", "nvmlShutdown")?,
            nvmlErrorString: sym(lib, "nvml", "nvmlErrorString")?,
            nvmlDeviceGetCount_v2: sym(lib, "nvml", "nvmlDeviceGetCount_v2")?,
            nvmlDeviceGetHandleByIndex_v2: sym(lib, "nvml", "nvmlDeviceGetHandleByIndex_v2")?,
            nvmlDeviceGetName: sym(lib, "nvml", "nvmlDeviceGetName")?,

            nvmlSystemGetDriverVersion: opt!(nvmlSystemGetDriverVersion),
            nvmlSystemGetNVMLVersion: opt!(nvmlSystemGetNVMLVersion),
            nvmlSystemGetCudaDriverVersion_v2: opt!(nvmlSystemGetCudaDriverVersion_v2),

            nvmlDeviceGetHandleByUUID: opt!(nvmlDeviceGetHandleByUUID),
            nvmlDeviceGetHandleByPciBusId_v2: opt!(nvmlDeviceGetHandleByPciBusId_v2),
            nvmlDeviceGetIndex: opt!(nvmlDeviceGetIndex),
            nvmlDeviceGetUUID: opt!(nvmlDeviceGetUUID),
            nvmlDeviceGetSerial: opt!(nvmlDeviceGetSerial),
            nvmlDeviceGetBoardPartNumber: opt!(nvmlDeviceGetBoardPartNumber),
            nvmlDeviceGetVbiosVersion: opt!(nvmlDeviceGetVbiosVersion),
            nvmlDeviceGetPciInfo_v3: opt!(nvmlDeviceGetPciInfo_v3),
            nvmlDeviceGetCudaComputeCapability: opt!(nvmlDeviceGetCudaComputeCapability),

            nvmlDeviceGetTemperatureV: opt!(nvmlDeviceGetTemperatureV),
            nvmlDeviceGetTemperature: opt!(nvmlDeviceGetTemperature),
            nvmlDeviceGetTemperatureThreshold: opt!(nvmlDeviceGetTemperatureThreshold),
            nvmlDeviceGetNumFans: opt!(nvmlDeviceGetNumFans),
            nvmlDeviceGetFanSpeed: opt!(nvmlDeviceGetFanSpeed),
            nvmlDeviceGetFanSpeed_v2: opt!(nvmlDeviceGetFanSpeed_v2),

            nvmlDeviceGetPowerUsage: opt!(nvmlDeviceGetPowerUsage),
            nvmlDeviceGetPowerManagementLimit: opt!(nvmlDeviceGetPowerManagementLimit),
            nvmlDeviceGetPowerManagementLimitConstraints: opt!(
                nvmlDeviceGetPowerManagementLimitConstraints
            ),
            nvmlDeviceGetPowerManagementDefaultLimit: opt!(
                nvmlDeviceGetPowerManagementDefaultLimit
            ),
            nvmlDeviceGetEnforcedPowerLimit: opt!(nvmlDeviceGetEnforcedPowerLimit),
            nvmlDeviceGetTotalEnergyConsumption: opt!(nvmlDeviceGetTotalEnergyConsumption),
            nvmlDeviceGetPerformanceState: opt!(nvmlDeviceGetPerformanceState),

            nvmlDeviceGetClockInfo: opt!(nvmlDeviceGetClockInfo),
            nvmlDeviceGetMaxClockInfo: opt!(nvmlDeviceGetMaxClockInfo),
            nvmlDeviceGetClock: opt!(nvmlDeviceGetClock),
            nvmlDeviceGetApplicationsClock: opt!(nvmlDeviceGetApplicationsClock),
            nvmlDeviceGetDefaultApplicationsClock: opt!(nvmlDeviceGetDefaultApplicationsClock),
            nvmlDeviceGetCurrentClocksEventReasons: opt!(nvmlDeviceGetCurrentClocksEventReasons),
            nvmlDeviceGetSupportedClocksEventReasons: opt!(
                nvmlDeviceGetSupportedClocksEventReasons
            ),

            nvmlDeviceGetUtilizationRates: opt!(nvmlDeviceGetUtilizationRates),
            nvmlDeviceGetMemoryInfo: opt!(nvmlDeviceGetMemoryInfo),
            nvmlDeviceGetMemoryInfo_v2: opt!(nvmlDeviceGetMemoryInfo_v2),
            nvmlDeviceGetBAR1MemoryInfo: opt!(nvmlDeviceGetBAR1MemoryInfo),

            nvmlDeviceGetCurrPcieLinkGeneration: opt!(nvmlDeviceGetCurrPcieLinkGeneration),
            nvmlDeviceGetCurrPcieLinkWidth: opt!(nvmlDeviceGetCurrPcieLinkWidth),
            nvmlDeviceGetMaxPcieLinkGeneration: opt!(nvmlDeviceGetMaxPcieLinkGeneration),
            nvmlDeviceGetMaxPcieLinkWidth: opt!(nvmlDeviceGetMaxPcieLinkWidth),
            nvmlDeviceGetPcieThroughput: opt!(nvmlDeviceGetPcieThroughput),
            nvmlDeviceGetPcieSpeed: opt!(nvmlDeviceGetPcieSpeed),

            nvmlDeviceGetEccMode: opt!(nvmlDeviceGetEccMode),
            nvmlDeviceGetTotalEccErrors: opt!(nvmlDeviceGetTotalEccErrors),
            nvmlDeviceGetMemoryErrorCounter: opt!(nvmlDeviceGetMemoryErrorCounter),

            nvmlDeviceGetNvLinkState: opt!(nvmlDeviceGetNvLinkState),
            nvmlDeviceGetNvLinkVersion: opt!(nvmlDeviceGetNvLinkVersion),
            nvmlDeviceGetNvLinkRemotePciInfo_v2: opt!(nvmlDeviceGetNvLinkRemotePciInfo_v2),
            nvmlDeviceGetNvLinkCapability: opt!(nvmlDeviceGetNvLinkCapability),
            nvmlDeviceGetP2PStatus: opt!(nvmlDeviceGetP2PStatus),
            nvmlDeviceGetTopologyCommonAncestor: opt!(nvmlDeviceGetTopologyCommonAncestor),

            nvmlDeviceGetMigMode: opt!(nvmlDeviceGetMigMode),
            nvmlDeviceGetComputeMode: opt!(nvmlDeviceGetComputeMode),
            nvmlDeviceGetPersistenceMode: opt!(nvmlDeviceGetPersistenceMode),
            nvmlDeviceGetComputeRunningProcesses_v3: opt!(nvmlDeviceGetComputeRunningProcesses_v3),

            nvmlDeviceSetGpuLockedClocks: opt!(nvmlDeviceSetGpuLockedClocks),
            nvmlDeviceResetGpuLockedClocks: opt!(nvmlDeviceResetGpuLockedClocks),
            nvmlDeviceSetMemoryLockedClocks: opt!(nvmlDeviceSetMemoryLockedClocks),
            nvmlDeviceResetMemoryLockedClocks: opt!(nvmlDeviceResetMemoryLockedClocks),
            nvmlDeviceSetApplicationsClocks: opt!(nvmlDeviceSetApplicationsClocks),
            nvmlDeviceResetApplicationsClocks: opt!(nvmlDeviceResetApplicationsClocks),
            nvmlDeviceSetPowerManagementLimit: opt!(nvmlDeviceSetPowerManagementLimit),
            nvmlDeviceSetEccMode: opt!(nvmlDeviceSetEccMode),
            nvmlDeviceSetPersistenceMode: opt!(nvmlDeviceSetPersistenceMode),
            nvmlDeviceSetComputeMode: opt!(nvmlDeviceSetComputeMode),
        })
    }
});

#[inline]
pub fn fns() -> Result<&'static NvmlFns, &'static LoadError> {
    FNS.as_ref()
}
pub fn is_available() -> bool {
    FNS.is_ok()
}

#[cfg(test)]
mod layout {
    use super::*;
    use std::mem::{offset_of, size_of};

    // Sizes and offsets derived from the header's field types: `unsigned int`
    // = 4, `unsigned long long` = 8 (8-aligned), `char[N]` = N, C enums = 4.

    #[test]
    fn pci_info() {
        // char[16], 5 × uint, char[32]
        assert_eq!(offset_of!(nvmlPciInfo_t, busIdLegacy), 0);
        assert_eq!(offset_of!(nvmlPciInfo_t, domain), 16);
        assert_eq!(offset_of!(nvmlPciInfo_t, bus), 20);
        assert_eq!(offset_of!(nvmlPciInfo_t, device), 24);
        assert_eq!(offset_of!(nvmlPciInfo_t, pciDeviceId), 28);
        assert_eq!(offset_of!(nvmlPciInfo_t, pciSubSystemId), 32);
        assert_eq!(offset_of!(nvmlPciInfo_t, busId), 36);
        assert_eq!(size_of::<nvmlPciInfo_t>(), 68);
    }

    #[test]
    fn utilization() {
        assert_eq!(offset_of!(nvmlUtilization_t, gpu), 0);
        assert_eq!(offset_of!(nvmlUtilization_t, memory), 4);
        assert_eq!(size_of::<nvmlUtilization_t>(), 8);
    }

    #[test]
    fn memory_v1_and_v2() {
        assert_eq!(offset_of!(nvmlMemory_t, total), 0);
        assert_eq!(offset_of!(nvmlMemory_t, free), 8);
        assert_eq!(offset_of!(nvmlMemory_t, used), 16);
        assert_eq!(size_of::<nvmlMemory_t>(), 24);

        // uint version, then 4 bytes padding before the first ull.
        assert_eq!(offset_of!(nvmlMemory_v2_t, version), 0);
        assert_eq!(offset_of!(nvmlMemory_v2_t, total), 8);
        assert_eq!(offset_of!(nvmlMemory_v2_t, reserved), 16);
        assert_eq!(offset_of!(nvmlMemory_v2_t, free), 24);
        assert_eq!(offset_of!(nvmlMemory_v2_t, used), 32);
        assert_eq!(size_of::<nvmlMemory_v2_t>(), 40);
    }

    #[test]
    fn bar1_memory() {
        assert_eq!(offset_of!(nvmlBAR1Memory_t, bar1Total), 0);
        assert_eq!(offset_of!(nvmlBAR1Memory_t, bar1Free), 8);
        assert_eq!(offset_of!(nvmlBAR1Memory_t, bar1Used), 16);
        assert_eq!(size_of::<nvmlBAR1Memory_t>(), 24);
    }

    #[test]
    fn process_info_v2() {
        // uint pid, pad 4, ull usedGpuMemory, uint, uint
        assert_eq!(offset_of!(nvmlProcessInfo_t, pid), 0);
        assert_eq!(offset_of!(nvmlProcessInfo_t, usedGpuMemory), 8);
        assert_eq!(offset_of!(nvmlProcessInfo_t, gpuInstanceId), 16);
        assert_eq!(offset_of!(nvmlProcessInfo_t, computeInstanceId), 20);
        assert_eq!(size_of::<nvmlProcessInfo_t>(), 24);
    }

    #[test]
    fn temperature_v1() {
        assert_eq!(offset_of!(nvmlTemperature_v1_t, version), 0);
        assert_eq!(offset_of!(nvmlTemperature_v1_t, sensorType), 4);
        assert_eq!(offset_of!(nvmlTemperature_v1_t, temperature), 8);
        assert_eq!(size_of::<nvmlTemperature_v1_t>(), 12);
    }

    #[test]
    fn struct_versions_follow_the_header_macro() {
        // sizeof | (ver << 24)
        assert_eq!(nvmlMemory_v2, 40 | (2 << 24));
        assert_eq!(nvmlMemory_v2, 0x0200_0028);
        assert_eq!(nvmlTemperature_v1, 12 | (1 << 24));
        assert_eq!(nvmlTemperature_v1, 0x0100_000C);
    }

    #[test]
    fn handle_is_pointer_sized() {
        assert_eq!(size_of::<nvmlDevice_t>(), size_of::<*mut c_void>());
    }

    #[test]
    fn codes_and_enums_are_four_bytes() {
        assert_eq!(size_of::<nvmlReturn_t>(), 4);
        assert_eq!(size_of::<nvmlEnableState_t>(), 4);
        assert_eq!(size_of::<nvmlPstates_t>(), 4);
        assert_eq!(size_of::<nvmlGpuP2PStatus_t>(), 4);
        assert_eq!(size_of::<nvmlGpuTopologyLevel_t>(), 4);
        assert_eq!(size_of::<nvmlComputeMode_t>(), 4);
        assert_eq!(size_of::<nvmlTemperatureSensors_t>(), 4);
        assert_eq!(size_of::<nvmlClockType_t>(), 4);
        assert_eq!(size_of::<nvmlGpuP2PCapsIndex_t>(), 4);
        assert_eq!(size_of::<nvmlMemoryLocation_t>(), 4);
    }
}

#[cfg(test)]
mod header_values {
    use super::*;

    #[test]
    fn return_codes() {
        assert_eq!(nvmlReturn_t::Success.raw(), 0);
        assert_eq!(nvmlReturn_t::ErrorNotSupported.raw(), 3);
        assert_eq!(nvmlReturn_t::ErrorNoPermission.raw(), 4);
        assert_eq!(nvmlReturn_t::ErrorInsufficientSize.raw(), 7);
        assert_eq!(nvmlReturn_t::ErrorFunctionNotFound.raw(), 13);
        assert_eq!(nvmlReturn_t::ErrorGpuIsLost.raw(), 15);
        assert_eq!(nvmlReturn_t::ErrorArgumentVersionMismatch.raw(), 25);
        assert_eq!(nvmlReturn_t::ErrorResetTypeNotSupported.raw(), 30);
        assert_eq!(nvmlReturn_t::ErrorUnknown.raw(), 999);
        assert_eq!(nvmlReturn_t::from_raw(31).name(), None);
    }

    #[test]
    fn written_enums() {
        assert_eq!(nvmlPstates_t::Pstate15.raw(), 15);
        assert_eq!(nvmlPstates_t::PstateUnknown.raw(), 32);
        assert_eq!(nvmlGpuP2PStatus_t::ChipsetNotSupported.raw(), 1);
        assert_eq!(nvmlGpuP2PStatus_t::NotSupported.raw(), 5);
        assert_eq!(nvmlGpuP2PStatus_t::Unknown.raw(), 6);
        assert_eq!(nvmlGpuTopologyLevel_t::Internal.raw(), 0);
        assert_eq!(nvmlGpuTopologyLevel_t::Single.raw(), 10);
        assert_eq!(nvmlGpuTopologyLevel_t::Multiple.raw(), 20);
        assert_eq!(nvmlGpuTopologyLevel_t::HostBridge.raw(), 30);
        assert_eq!(nvmlGpuTopologyLevel_t::Node.raw(), 40);
        assert_eq!(nvmlGpuTopologyLevel_t::System.raw(), 50);
        assert_eq!(nvmlGpuTopologyLevel_t::Cpu, nvmlGpuTopologyLevel_t::Node);
        assert_eq!(nvmlComputeMode_t::ExclusiveProcess.raw(), 3);
        assert_eq!(nvmlEnableState_t::FeatureEnabled.raw(), 1);
        assert_eq!(nvmlTemperatureSensors_t::GpuMax.raw(), 1);
    }

    #[test]
    fn input_enums() {
        assert_eq!(nvmlClockType_t::Video as u32, 3);
        assert_eq!(nvmlClockId_t::CustomerBoostMax as u32, 3);
        assert_eq!(nvmlTemperatureThresholds_t::GpsCurr as u32, 7);
        assert_eq!(nvmlEccCounterType_t::AggregateEcc as u32, 1);
        assert_eq!(nvmlMemoryErrorType_t::Uncorrected as u32, 1);
        assert_eq!(nvmlMemoryLocation_t::DeviceMemory as u32, 2);
        assert_eq!(nvmlMemoryLocation_t::Sram as u32, 7);
        assert_eq!(nvmlPcieUtilCounter_t::RxBytes as u32, 1);
        assert_eq!(nvmlNvLinkCapability_t::Valid as u32, 5);
        assert_eq!(nvmlGpuP2PCapsIndex_t::Atomics as u32, 3);
        assert_eq!(nvmlGpuP2PCapsIndex_t::Pci as u32, 4);
        assert_eq!(nvmlGpuP2PCapsIndex_t::Unknown as u32, 5);
    }

    #[test]
    fn constants() {
        assert_eq!(NVML_CLOCK_LIMIT_ID_TDP, 0xffff_ff01);
        assert_eq!(NVML_CLOCK_LIMIT_ID_UNLIMITED, 0xffff_ff02);
        assert_eq!(nvmlClocksThrottleReasonHwSlowdown, 0x8);
        assert_eq!(nvmlClocksEventReasonReliability, 0x400);
        assert_eq!(nvmlClocksEventReasonAll, 0x7ff);
        assert_eq!(NVML_DEVICE_UUID_V2_BUFFER_SIZE, 96);
        assert_eq!(NVML_DEVICE_SERIAL_BUFFER_SIZE, 30);
        assert_eq!(NVML_NVLINK_MAX_LINKS, 36);
        assert_eq!(NVML_VALUE_NOT_AVAILABLE_ULL, u64::MAX);
    }
}
