//! NVML — GPU telemetry and hardware control through the stock NVIDIA
//! driver's management library (`libnvidia-ml.so.1` / `nvml.dll`).
//!
//! NVML is a userspace API that ships with the display driver, so everything
//! here works without the CUDA Toolkit and without a CUDA context: reading
//! temperature, power, clocks, utilization, PCIe/NVLink link state, ECC
//! counters and P2P capability, and — with root/administrator rights —
//! locking clocks, capping power, and switching ECC / persistence / compute
//! modes.
//!
//! # Lifetime
//!
//! NVML is initialised once per process, on first use, and never shut down.
//! `nvmlInit_v2` is reference-counted inside NVML, but a device handle is only
//! valid while the count is non-zero; a process-lifetime initialisation means
//! an [`NvmlDevice`] is a plain `Copy` handle with no lifetime to track, and
//! no thread can invalidate another thread's handles by shutting down. This
//! mirrors how [`crate::drv`] treats `cuInit`. [`Nvml`] is a zero-sized proof
//! that initialisation succeeded.
//!
//! # Unsupported features
//!
//! Many queries are product-dependent (ECC on GeForce, NVLink on PCIe-only
//! boards, MIG before Ampere datacenter parts, …). They return an
//! [`NvmlError`] for which [`NvmlError::is_not_supported`] is `true` — whether
//! NVML answered `NVML_ERROR_NOT_SUPPORTED` / `NVML_ERROR_FUNCTION_NOT_FOUND`
//! or the installed driver does not export the entry point at all. Nothing in
//! this module panics on an unsupported feature.
//!
//! # Privileges
//!
//! Every `set_*` / `reset_*` method requires root (Linux) or administrator
//! (Windows). Unprivileged callers get an error for which
//! [`NvmlError::is_no_permission`] is `true`.

use crate::drv;
use iron_cuda_sys::nvml as sys;
use std::ffi::{c_char, c_uint, CStr, CString};
use std::sync::OnceLock;

pub use sys::{
    nvmlClockId_t as ClockId, nvmlClockType_t as ClockType, nvmlComputeMode_t as ComputeMode,
    nvmlEccCounterType_t as EccCounterType, nvmlGpuP2PCapsIndex_t as P2pCap,
    nvmlGpuP2PStatus_t as P2pStatus, nvmlGpuTopologyLevel_t as TopologyLevel,
    nvmlMemoryErrorType_t as MemoryErrorType, nvmlMemoryLocation_t as MemoryLocation,
    nvmlNvLinkCapability_t as NvLinkCapability, nvmlPcieUtilCounter_t as PcieCounter,
    nvmlPstates_t as PState, nvmlReturn_t as NvmlReturn,
    nvmlTemperatureThresholds_t as TemperatureThreshold,
};

/// Symbolic value for [`NvmlDevice::set_locked_clocks`]: lock to the TDP clock
/// (`NVML_CLOCK_LIMIT_ID_TDP`). Must be paired with another symbolic value.
pub const CLOCK_LIMIT_TDP: u32 = sys::NVML_CLOCK_LIMIT_ID_TDP;
/// Symbolic value for [`NvmlDevice::set_locked_clocks`]: no limit on this
/// bound (`NVML_CLOCK_LIMIT_ID_UNLIMITED`). Must be paired with another
/// symbolic value.
pub const CLOCK_LIMIT_UNLIMITED: u32 = sys::NVML_CLOCK_LIMIT_ID_UNLIMITED;

// ════════════════════════════════════════════════════════════════════════════
// Errors
// ════════════════════════════════════════════════════════════════════════════

/// Error from an NVML call.
#[derive(Debug, Clone)]
pub enum NvmlError {
    /// `libnvidia-ml` / `nvml.dll` could not be loaded (no NVIDIA driver).
    NotAvailable {
        /// Loader error message.
        detail: String,
    },
    /// The installed driver's NVML does not export this entry point.
    FunctionNotFound {
        /// Name of the missing C symbol.
        symbol: &'static str,
    },
    /// An NVML call returned something other than `NVML_SUCCESS`.
    Nvml {
        /// Name of the NVML function that failed.
        op: &'static str,
        /// Status code it returned.
        code: NvmlReturn,
        /// Text from `nvmlErrorString` for `code`.
        message: String,
    },
    /// A host-side precondition was violated (e.g. an interior NUL in a
    /// UUID string).
    Precondition {
        /// Operation whose precondition was violated.
        op: &'static str,
        /// Description of the violated precondition.
        msg: String,
    },
}

impl NvmlError {
    /// The NVML status code, when the error came from an NVML call.
    pub fn code(&self) -> Option<NvmlReturn> {
        match self {
            Self::Nvml { code, .. } => Some(*code),
            _ => None,
        }
    }

    /// `true` when the device or driver does not offer the feature:
    /// `NVML_ERROR_NOT_SUPPORTED`, `NVML_ERROR_FUNCTION_NOT_FOUND`, or an
    /// entry point the loaded library does not export.
    pub fn is_not_supported(&self) -> bool {
        match self {
            Self::FunctionNotFound { .. } => true,
            Self::Nvml { code, .. } => {
                *code == NvmlReturn::ErrorNotSupported || *code == NvmlReturn::ErrorFunctionNotFound
            }
            _ => false,
        }
    }

    /// `true` for `NVML_ERROR_NO_PERMISSION` — the call needs root/administrator.
    pub fn is_no_permission(&self) -> bool {
        self.code() == Some(NvmlReturn::ErrorNoPermission)
    }

    /// Numeric code suitable for `ironaccelerator_core::Error::Backend.code`:
    /// the raw `nvmlReturn_t`, `-1` when NVML is not loadable, `-2` for a
    /// precondition failure, and `NVML_ERROR_FUNCTION_NOT_FOUND` for a missing
    /// entry point.
    pub fn numeric(&self) -> i64 {
        match self {
            Self::NotAvailable { .. } => -1,
            Self::FunctionNotFound { .. } => NvmlReturn::ErrorFunctionNotFound.raw() as i64,
            Self::Nvml { code, .. } => code.raw() as i64,
            Self::Precondition { .. } => -2,
        }
    }
}

impl std::fmt::Display for NvmlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAvailable { detail } => write!(f, "nvml not available: {detail}"),
            Self::FunctionNotFound { symbol } => {
                write!(
                    f,
                    "{symbol}: not exported by the installed NVML (not supported)"
                )
            }
            Self::Nvml { op, code, message } => write!(f, "{op}: {code:?} ({message})"),
            Self::Precondition { op, msg } => write!(f, "{op}: {msg}"),
        }
    }
}

impl std::error::Error for NvmlError {}

impl From<NvmlError> for ironaccelerator_core::Error {
    fn from(e: NvmlError) -> Self {
        ironaccelerator_core::Error::Backend {
            backend: ironaccelerator_core::BackendKind::Cuda,
            code: e.numeric(),
        }
    }
}

/// Result alias for this module's [`NvmlError`].
pub type Result<T> = std::result::Result<T, NvmlError>;

fn fns() -> Result<&'static sys::NvmlFns> {
    sys::fns().map_err(|e| NvmlError::NotAvailable {
        detail: format!("{e}"),
    })
}

fn error_string(f: &sys::NvmlFns, code: NvmlReturn) -> String {
    unsafe {
        let p = (f.nvmlErrorString)(code);
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

fn nvml_err(f: &sys::NvmlFns, op: &'static str, code: NvmlReturn) -> NvmlError {
    NvmlError::Nvml {
        op,
        code,
        message: error_string(f, code),
    }
}

fn check(f: &sys::NvmlFns, op: &'static str, code: NvmlReturn) -> Result<()> {
    if code.is_ok() {
        Ok(())
    } else {
        Err(nvml_err(f, op, code))
    }
}

fn need<T>(sym: Option<T>, symbol: &'static str) -> Result<T> {
    sym.ok_or(NvmlError::FunctionNotFound { symbol })
}

/// Resolve an optional entry point by field name, failing with
/// [`NvmlError::FunctionNotFound`] when the driver does not export it.
macro_rules! opt {
    ($f:expr, $name:ident) => {
        need($f.$name, stringify!($name))?
    };
}

/// Convert a NUL-terminated C buffer to a `String`.
fn buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| u8::from_ne_bytes(c.to_ne_bytes()))
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

static INIT: OnceLock<Result<()>> = OnceLock::new();

fn ensure_init() -> Result<&'static sys::NvmlFns> {
    let f = fns()?;
    INIT.get_or_init(|| unsafe { check(f, "nvmlInit_v2", (f.nvmlInit_v2)()) })
        .clone()?;
    Ok(f)
}

// ════════════════════════════════════════════════════════════════════════════
// System
// ════════════════════════════════════════════════════════════════════════════

/// Proof that NVML is loaded and initialised; entry point for system-level
/// queries. A `Copy` token holding the resolved function table.
#[derive(Copy, Clone)]
pub struct Nvml {
    f: &'static sys::NvmlFns,
}

impl std::fmt::Debug for Nvml {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Nvml")
    }
}

impl Nvml {
    /// Load NVML and call `nvmlInit_v2` (once per process; later calls return
    /// the cached outcome).
    pub fn init() -> Result<Self> {
        Ok(Self { f: ensure_init()? })
    }

    /// `true` if the NVML library loads (does not initialise it).
    pub fn is_available() -> bool {
        sys::is_available()
    }

    /// Number of GPUs NVML can see (`nvmlDeviceGetCount_v2`). NVML ignores
    /// `CUDA_VISIBLE_DEVICES`, so this can exceed [`drv::Device::count`].
    pub fn device_count(&self) -> Result<u32> {
        let mut n: c_uint = 0;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetCount_v2",
                (self.f.nvmlDeviceGetCount_v2)(&mut n),
            )?;
        }
        Ok(n)
    }

    /// Open the device at NVML index `index` (see [`NvmlDevice::by_index`]).
    pub fn device(&self, index: u32) -> Result<NvmlDevice> {
        NvmlDevice::by_index(index)
    }

    /// Installed display-driver version, e.g. `"581.42"`
    /// (`nvmlSystemGetDriverVersion`).
    pub fn driver_version(&self) -> Result<String> {
        let g = opt!(self.f, nvmlSystemGetDriverVersion);
        let mut buf = [0 as c_char; sys::NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE];
        unsafe {
            check(
                self.f,
                "nvmlSystemGetDriverVersion",
                g(buf.as_mut_ptr(), buf.len() as c_uint),
            )?;
        }
        Ok(buf_to_string(&buf))
    }

    /// NVML library version string (`nvmlSystemGetNVMLVersion`).
    pub fn nvml_version(&self) -> Result<String> {
        let g = opt!(self.f, nvmlSystemGetNVMLVersion);
        let mut buf = [0 as c_char; sys::NVML_SYSTEM_NVML_VERSION_BUFFER_SIZE];
        unsafe {
            check(
                self.f,
                "nvmlSystemGetNVMLVersion",
                g(buf.as_mut_ptr(), buf.len() as c_uint),
            )?;
        }
        Ok(buf_to_string(&buf))
    }

    /// CUDA driver API version, as `cuDriverGetVersion` reports it
    /// (`1000 * major + 10 * minor`; `nvmlSystemGetCudaDriverVersion_v2`).
    pub fn cuda_driver_version(&self) -> Result<i32> {
        let g = opt!(self.f, nvmlSystemGetCudaDriverVersion_v2);
        let mut v = 0;
        unsafe {
            check(self.f, "nvmlSystemGetCudaDriverVersion_v2", g(&mut v))?;
        }
        Ok(v)
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Value types
// ════════════════════════════════════════════════════════════════════════════

/// PCI location and identity of a GPU (from `nvmlPciInfo_t`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PciInfo {
    /// PCI domain.
    pub domain: u32,
    /// PCI bus.
    pub bus: u32,
    /// Device number on the bus.
    pub device: u32,
    /// Combined 16-bit device id (high) and 16-bit vendor id (low).
    pub pci_device_id: u32,
    /// 32-bit subsystem device id.
    pub pci_subsystem_id: u32,
    /// `domain:bus:device.function` string, as accepted by
    /// [`NvmlDevice::by_pci_bus_id`].
    pub bus_id: String,
}

impl From<&sys::nvmlPciInfo_t> for PciInfo {
    fn from(p: &sys::nvmlPciInfo_t) -> Self {
        Self {
            domain: p.domain,
            bus: p.bus,
            device: p.device,
            pci_device_id: p.pciDeviceId,
            pci_subsystem_id: p.pciSubSystemId,
            bus_id: buf_to_string(&p.busId),
        }
    }
}

/// GPU and memory-controller utilization over the last sample period, in
/// percent (`nvmlUtilization_t`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Utilization {
    /// Percent of time one or more kernels was executing.
    pub gpu: u32,
    /// Percent of time device memory was being read or written.
    pub memory: u32,
}

/// Framebuffer memory, in bytes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MemoryInfo {
    /// Total physical device memory.
    pub total: u64,
    /// Memory reserved for the driver/firmware; `None` when only the v1 query
    /// (`nvmlDeviceGetMemoryInfo`) is available.
    pub reserved: Option<u64>,
    /// Unallocated memory.
    pub free: u64,
    /// Allocated memory.
    pub used: u64,
}

/// BAR1 aperture memory, in bytes (`nvmlBAR1Memory_t`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Bar1Memory {
    /// Total BAR1 memory.
    pub total: u64,
    /// Unallocated BAR1 memory.
    pub free: u64,
    /// Allocated BAR1 memory.
    pub used: u64,
}

/// Current and maximum PCIe link generation and width.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PcieLink {
    /// Current link generation.
    pub current_gen: u32,
    /// Current link width (lanes).
    pub current_width: u32,
    /// Maximum link generation supported by both the GPU and the slot.
    pub max_gen: u32,
    /// Maximum link width supported by both the GPU and the slot.
    pub max_width: u32,
}

/// A mode with a current value and a value pending until the next reboot or
/// reset (ECC mode, MIG mode).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PendingMode {
    /// Mode currently in effect.
    pub current: bool,
    /// Mode that takes effect after the next reboot / GPU reset.
    pub pending: bool,
}

/// One process with a compute context on the GPU (`nvmlProcessInfo_t`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProcessInfo {
    /// Process id.
    pub pid: u32,
    /// GPU memory used by the process, in bytes. `None` where NVML reports
    /// `NVML_VALUE_NOT_AVAILABLE` (always the case under Windows WDDM).
    pub used_gpu_memory: Option<u64>,
    /// GPU instance id when MIG is enabled.
    pub gpu_instance_id: Option<u32>,
    /// Compute instance id when MIG is enabled.
    pub compute_instance_id: Option<u32>,
}

impl From<&sys::nvmlProcessInfo_t> for ProcessInfo {
    fn from(p: &sys::nvmlProcessInfo_t) -> Self {
        let id = |v: u32| (v != sys::NVML_VALUE_NOT_AVAILABLE_UINT).then_some(v);
        Self {
            pid: p.pid,
            used_gpu_memory: (p.usedGpuMemory != sys::NVML_VALUE_NOT_AVAILABLE_ULL)
                .then_some(p.usedGpuMemory),
            gpu_instance_id: id(p.gpuInstanceId),
            compute_instance_id: id(p.computeInstanceId),
        }
    }
}

/// Bitmask of reasons the clocks are below their maximum
/// (`nvmlClocksEventReason*`, formerly "throttle reasons").
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default)]
pub struct ClocksEventReasons(pub u64);

impl ClocksEventReasons {
    /// No reason — clocks are as high as possible.
    pub const NONE: Self = Self(sys::nvmlClocksEventReasonNone);
    /// Nothing is running; clocks are idling down.
    pub const GPU_IDLE: Self = Self(sys::nvmlClocksEventReasonGpuIdle);
    /// Clocks held at application-clock settings.
    pub const APPLICATIONS_CLOCKS_SETTING: Self =
        Self(sys::nvmlClocksEventReasonApplicationsClocksSetting);
    /// Software power cap (power limit) reached.
    pub const SW_POWER_CAP: Self = Self(sys::nvmlClocksEventReasonSwPowerCap);
    /// Hardware slowdown (thermal or power brake), factor ≥ 2.
    pub const HW_SLOWDOWN: Self = Self(sys::nvmlClocksThrottleReasonHwSlowdown);
    /// Held down to match another GPU in a sync-boost group.
    pub const SYNC_BOOST: Self = Self(sys::nvmlClocksEventReasonSyncBoost);
    /// Software thermal slowdown.
    pub const SW_THERMAL_SLOWDOWN: Self = Self(sys::nvmlClocksEventReasonSwThermalSlowdown);
    /// Hardware thermal slowdown.
    pub const HW_THERMAL_SLOWDOWN: Self = Self(sys::nvmlClocksThrottleReasonHwThermalSlowdown);
    /// Hardware power-brake slowdown (external signal).
    pub const HW_POWER_BRAKE_SLOWDOWN: Self =
        Self(sys::nvmlClocksThrottleReasonHwPowerBrakeSlowdown);
    /// Limited by a display clock setting.
    pub const DISPLAY_CLOCK_SETTING: Self = Self(sys::nvmlClocksEventReasonDisplayClockSetting);
    /// Board-limit policy.
    pub const BOARD_LIMIT: Self = Self(sys::nvmlClocksEventReasonBoardLimit);
    /// Reliability policy.
    pub const RELIABILITY: Self = Self(sys::nvmlClocksEventReasonReliability);
    /// Every reason the header defines.
    pub const ALL: Self = Self(sys::nvmlClocksEventReasonAll);

    const NAMED: [(Self, &'static str); 11] = [
        (Self::GPU_IDLE, "GpuIdle"),
        (
            Self::APPLICATIONS_CLOCKS_SETTING,
            "ApplicationsClocksSetting",
        ),
        (Self::SW_POWER_CAP, "SwPowerCap"),
        (Self::HW_SLOWDOWN, "HwSlowdown"),
        (Self::SYNC_BOOST, "SyncBoost"),
        (Self::SW_THERMAL_SLOWDOWN, "SwThermalSlowdown"),
        (Self::HW_THERMAL_SLOWDOWN, "HwThermalSlowdown"),
        (Self::HW_POWER_BRAKE_SLOWDOWN, "HwPowerBrakeSlowdown"),
        (Self::DISPLAY_CLOCK_SETTING, "DisplayClockSetting"),
        (Self::BOARD_LIMIT, "BoardLimit"),
        (Self::RELIABILITY, "Reliability"),
    ];

    /// Raw bitmask.
    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }
    /// `true` when no bit is set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
    /// `true` when every bit of `other` is set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    /// Names of the set bits the header defines, in bit order.
    pub fn names(self) -> Vec<&'static str> {
        Self::NAMED
            .iter()
            .filter(|(r, _)| self.contains(*r))
            .map(|(_, n)| *n)
            .collect()
    }
}

impl std::fmt::Debug for ClocksEventReasons {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let unknown = self.0 & !Self::ALL.0;
        write!(f, "ClocksEventReasons({:#x}: {:?}", self.0, self.names())?;
        if unknown != 0 {
            write!(f, " + unknown {unknown:#x}")?;
        }
        f.write_str(")")
    }
}

impl std::ops::BitOr for ClocksEventReasons {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

fn enable_state(on: bool) -> sys::nvmlEnableState_t {
    if on {
        sys::nvmlEnableState_t::FeatureEnabled
    } else {
        sys::nvmlEnableState_t::FeatureDisabled
    }
}

/// Format a 16-byte CUDA UUID the way NVML prints GPU UUIDs:
/// `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` (lowercase hex).
pub fn format_gpu_uuid(bytes: &[u8; 16]) -> String {
    let h = |r: std::ops::Range<usize>| -> String {
        bytes[r].iter().map(|b| format!("{b:02x}")).collect()
    };
    format!(
        "GPU-{}-{}-{}-{}-{}",
        h(0..4),
        h(4..6),
        h(6..8),
        h(8..10),
        h(10..16)
    )
}

// ════════════════════════════════════════════════════════════════════════════
// Device
// ════════════════════════════════════════════════════════════════════════════

/// An NVML device handle (`nvmlDevice_t`). Valid for the life of the process
/// (see the [module docs](self#lifetime)).
#[derive(Copy, Clone)]
pub struct NvmlDevice {
    handle: sys::nvmlDevice_t,
    f: &'static sys::NvmlFns,
}

impl std::fmt::Debug for NvmlDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("NvmlDevice").field(&self.handle.0).finish()
    }
}

impl PartialEq for NvmlDevice {
    fn eq(&self, other: &Self) -> bool {
        self.handle == other.handle
    }
}
impl Eq for NvmlDevice {}

impl NvmlDevice {
    /// Open the device at NVML index `index` (`nvmlDeviceGetHandleByIndex_v2`).
    /// NVML indices follow PCI bus order and may differ from CUDA ordinals;
    /// use [`NvmlDevice::from_cuda`] to map a CUDA device.
    pub fn by_index(index: u32) -> Result<Self> {
        let f = ensure_init()?;
        let mut handle = sys::nvmlDevice_t::default();
        unsafe {
            check(
                f,
                "nvmlDeviceGetHandleByIndex_v2",
                (f.nvmlDeviceGetHandleByIndex_v2)(index, &mut handle),
            )?;
        }
        Ok(Self { handle, f })
    }

    /// Open a device by its UUID string, e.g.
    /// `"GPU-a5954577-c89a-9339-6290-f5164099fa49"`
    /// (`nvmlDeviceGetHandleByUUID`).
    pub fn by_uuid(uuid: &str) -> Result<Self> {
        let f = ensure_init()?;
        let g = opt!(f, nvmlDeviceGetHandleByUUID);
        let c = CString::new(uuid).map_err(|_| NvmlError::Precondition {
            op: "nvmlDeviceGetHandleByUUID",
            msg: "uuid contains an interior NUL".into(),
        })?;
        let mut handle = sys::nvmlDevice_t::default();
        unsafe {
            check(f, "nvmlDeviceGetHandleByUUID", g(c.as_ptr(), &mut handle))?;
        }
        Ok(Self { handle, f })
    }

    /// Open a device by PCI bus id, `domain:bus:device.function` in hex, e.g.
    /// `"00000000:01:00.0"` (`nvmlDeviceGetHandleByPciBusId_v2`).
    pub fn by_pci_bus_id(bus_id: &str) -> Result<Self> {
        let f = ensure_init()?;
        let g = opt!(f, nvmlDeviceGetHandleByPciBusId_v2);
        let c = CString::new(bus_id).map_err(|_| NvmlError::Precondition {
            op: "nvmlDeviceGetHandleByPciBusId_v2",
            msg: "bus id contains an interior NUL".into(),
        })?;
        let mut handle = sys::nvmlDevice_t::default();
        unsafe {
            check(
                f,
                "nvmlDeviceGetHandleByPciBusId_v2",
                g(c.as_ptr(), &mut handle),
            )?;
        }
        Ok(Self { handle, f })
    }

    /// The NVML device backing a CUDA device. Matches by UUID
    /// (`cuDeviceGetUuid_v2` → `nvmlDeviceGetHandleByUUID`), so it is correct
    /// regardless of `CUDA_VISIBLE_DEVICES` or `CUDA_DEVICE_ORDER`.
    pub fn from_cuda(dev: &drv::Device) -> Result<Self> {
        let uuid = dev.uuid().map_err(|e| NvmlError::Precondition {
            op: "NvmlDevice::from_cuda",
            msg: format!("could not read the CUDA device UUID: {e}"),
        })?;
        Self::by_uuid(&format_gpu_uuid(&uuid.bytes))
    }

    /// Raw `nvmlDevice_t` for calls this module does not wrap.
    #[inline]
    pub fn raw(&self) -> sys::nvmlDevice_t {
        self.handle
    }

    fn string(
        &self,
        op: &'static str,
        g: unsafe extern "C" fn(sys::nvmlDevice_t, *mut c_char, c_uint) -> NvmlReturn,
        buf: &mut [c_char],
    ) -> Result<String> {
        unsafe {
            check(
                self.f,
                op,
                g(self.handle, buf.as_mut_ptr(), buf.len() as c_uint),
            )?;
        }
        Ok(buf_to_string(buf))
    }

    fn u32_query(
        &self,
        op: &'static str,
        g: unsafe extern "C" fn(sys::nvmlDevice_t, *mut c_uint) -> NvmlReturn,
    ) -> Result<u32> {
        let mut v: c_uint = 0;
        unsafe {
            check(self.f, op, g(self.handle, &mut v))?;
        }
        Ok(v)
    }

    fn u64_query(
        &self,
        op: &'static str,
        g: unsafe extern "C" fn(sys::nvmlDevice_t, *mut u64) -> NvmlReturn,
    ) -> Result<u64> {
        let mut v: u64 = 0;
        unsafe {
            check(self.f, op, g(self.handle, &mut v))?;
        }
        Ok(v)
    }

    fn clock_query(
        &self,
        op: &'static str,
        g: unsafe extern "C" fn(sys::nvmlDevice_t, ClockType, *mut c_uint) -> NvmlReturn,
        ty: ClockType,
    ) -> Result<u32> {
        let mut v: c_uint = 0;
        unsafe {
            check(self.f, op, g(self.handle, ty, &mut v))?;
        }
        Ok(v)
    }

    fn unit(
        &self,
        op: &'static str,
        g: unsafe extern "C" fn(sys::nvmlDevice_t) -> NvmlReturn,
    ) -> Result<()> {
        unsafe { check(self.f, op, g(self.handle)) }
    }

    // ── Identity ────────────────────────────────────────────────────────────

    /// Product name, e.g. `"NVIDIA GeForce RTX 3090 Ti"` (`nvmlDeviceGetName`).
    pub fn name(&self) -> Result<String> {
        let mut buf = [0 as c_char; sys::NVML_DEVICE_NAME_V2_BUFFER_SIZE];
        self.string("nvmlDeviceGetName", self.f.nvmlDeviceGetName, &mut buf)
    }

    /// Globally unique UUID string, `GPU-…` (`nvmlDeviceGetUUID`).
    pub fn uuid(&self) -> Result<String> {
        let g = opt!(self.f, nvmlDeviceGetUUID);
        let mut buf = [0 as c_char; sys::NVML_DEVICE_UUID_V2_BUFFER_SIZE];
        self.string("nvmlDeviceGetUUID", g, &mut buf)
    }

    /// Board serial number (`nvmlDeviceGetSerial`). Typically not supported
    /// on GeForce boards.
    pub fn serial(&self) -> Result<String> {
        let g = opt!(self.f, nvmlDeviceGetSerial);
        let mut buf = [0 as c_char; sys::NVML_DEVICE_SERIAL_BUFFER_SIZE];
        self.string("nvmlDeviceGetSerial", g, &mut buf)
    }

    /// Board part number (`nvmlDeviceGetBoardPartNumber`).
    pub fn board_part_number(&self) -> Result<String> {
        let g = opt!(self.f, nvmlDeviceGetBoardPartNumber);
        let mut buf = [0 as c_char; sys::NVML_DEVICE_PART_NUMBER_BUFFER_SIZE];
        self.string("nvmlDeviceGetBoardPartNumber", g, &mut buf)
    }

    /// VBIOS version string (`nvmlDeviceGetVbiosVersion`).
    pub fn vbios_version(&self) -> Result<String> {
        let g = opt!(self.f, nvmlDeviceGetVbiosVersion);
        let mut buf = [0 as c_char; sys::NVML_DEVICE_VBIOS_VERSION_BUFFER_SIZE];
        self.string("nvmlDeviceGetVbiosVersion", g, &mut buf)
    }

    /// NVML index of this device (`nvmlDeviceGetIndex`).
    pub fn index(&self) -> Result<u32> {
        self.u32_query("nvmlDeviceGetIndex", opt!(self.f, nvmlDeviceGetIndex))
    }

    /// PCI location and ids (`nvmlDeviceGetPciInfo_v3`).
    pub fn pci_info(&self) -> Result<PciInfo> {
        let g = opt!(self.f, nvmlDeviceGetPciInfo_v3);
        let mut p = sys::nvmlPciInfo_t::default();
        unsafe {
            check(self.f, "nvmlDeviceGetPciInfo_v3", g(self.handle, &mut p))?;
        }
        Ok(PciInfo::from(&p))
    }

    /// CUDA compute capability `(major, minor)`
    /// (`nvmlDeviceGetCudaComputeCapability`).
    pub fn cuda_compute_capability(&self) -> Result<(i32, i32)> {
        let g = opt!(self.f, nvmlDeviceGetCudaComputeCapability);
        let (mut major, mut minor) = (0, 0);
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetCudaComputeCapability",
                g(self.handle, &mut major, &mut minor),
            )?;
        }
        Ok((major, minor))
    }

    // ── Thermals and fans ───────────────────────────────────────────────────

    /// GPU die temperature in °C. Uses `nvmlDeviceGetTemperatureV` (signed,
    /// NVML 12.x+) and falls back to the deprecated `nvmlDeviceGetTemperature`
    /// on drivers that lack it.
    pub fn temperature_c(&self) -> Result<i32> {
        if let Some(g) = self.f.nvmlDeviceGetTemperatureV {
            let mut t = sys::nvmlTemperature_v1_t {
                version: sys::nvmlTemperature_v1,
                sensorType: sys::nvmlTemperatureSensors_t::Gpu,
                temperature: 0,
            };
            unsafe {
                check(self.f, "nvmlDeviceGetTemperatureV", g(self.handle, &mut t))?;
            }
            return Ok(t.temperature);
        }
        let g = opt!(self.f, nvmlDeviceGetTemperature);
        let mut v: c_uint = 0;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetTemperature",
                g(self.handle, sys::nvmlTemperatureSensors_t::Gpu, &mut v),
            )?;
        }
        Ok(v as i32)
    }

    /// A temperature threshold in °C, e.g. [`TemperatureThreshold::Slowdown`]
    /// (`nvmlDeviceGetTemperatureThreshold`).
    pub fn temperature_threshold_c(&self, which: TemperatureThreshold) -> Result<u32> {
        let g = opt!(self.f, nvmlDeviceGetTemperatureThreshold);
        let mut v: c_uint = 0;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetTemperatureThreshold",
                g(self.handle, which, &mut v),
            )?;
        }
        Ok(v)
    }

    /// Number of fans on the board (`nvmlDeviceGetNumFans`).
    pub fn num_fans(&self) -> Result<u32> {
        self.u32_query("nvmlDeviceGetNumFans", opt!(self.f, nvmlDeviceGetNumFans))
    }

    /// Intended fan speed as a percentage of the maximum noise-tolerance
    /// speed; may exceed 100 (`nvmlDeviceGetFanSpeed`).
    pub fn fan_speed_pct(&self) -> Result<u32> {
        self.u32_query("nvmlDeviceGetFanSpeed", opt!(self.f, nvmlDeviceGetFanSpeed))
    }

    /// Intended speed of fan `fan`, in percent (`nvmlDeviceGetFanSpeed_v2`).
    pub fn fan_speed_pct_of(&self, fan: u32) -> Result<u32> {
        let g = opt!(self.f, nvmlDeviceGetFanSpeed_v2);
        let mut v: c_uint = 0;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetFanSpeed_v2",
                g(self.handle, fan, &mut v),
            )?;
        }
        Ok(v)
    }

    // ── Power ───────────────────────────────────────────────────────────────

    /// Current board power draw in milliwatts (`nvmlDeviceGetPowerUsage`).
    pub fn power_usage_mw(&self) -> Result<u32> {
        self.u32_query(
            "nvmlDeviceGetPowerUsage",
            opt!(self.f, nvmlDeviceGetPowerUsage),
        )
    }

    /// Configured power-management limit in milliwatts
    /// (`nvmlDeviceGetPowerManagementLimit`).
    pub fn power_limit_mw(&self) -> Result<u32> {
        self.u32_query(
            "nvmlDeviceGetPowerManagementLimit",
            opt!(self.f, nvmlDeviceGetPowerManagementLimit),
        )
    }

    /// `(min, max)` accepted by [`NvmlDevice::set_power_limit_mw`], in
    /// milliwatts (`nvmlDeviceGetPowerManagementLimitConstraints`).
    pub fn power_limit_constraints_mw(&self) -> Result<(u32, u32)> {
        let g = opt!(self.f, nvmlDeviceGetPowerManagementLimitConstraints);
        let (mut lo, mut hi): (c_uint, c_uint) = (0, 0);
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetPowerManagementLimitConstraints",
                g(self.handle, &mut lo, &mut hi),
            )?;
        }
        Ok((lo, hi))
    }

    /// Default power-management limit in milliwatts
    /// (`nvmlDeviceGetPowerManagementDefaultLimit`).
    pub fn default_power_limit_mw(&self) -> Result<u32> {
        self.u32_query(
            "nvmlDeviceGetPowerManagementDefaultLimit",
            opt!(self.f, nvmlDeviceGetPowerManagementDefaultLimit),
        )
    }

    /// Effective power limit after all limiters, in milliwatts
    /// (`nvmlDeviceGetEnforcedPowerLimit`).
    pub fn enforced_power_limit_mw(&self) -> Result<u32> {
        self.u32_query(
            "nvmlDeviceGetEnforcedPowerLimit",
            opt!(self.f, nvmlDeviceGetEnforcedPowerLimit),
        )
    }

    /// Energy consumed since the driver was last loaded, in millijoules
    /// (`nvmlDeviceGetTotalEnergyConsumption`).
    pub fn total_energy_mj(&self) -> Result<u64> {
        self.u64_query(
            "nvmlDeviceGetTotalEnergyConsumption",
            opt!(self.f, nvmlDeviceGetTotalEnergyConsumption),
        )
    }

    /// Current performance state, P0 (max) … P15 (min)
    /// (`nvmlDeviceGetPerformanceState`).
    pub fn pstate(&self) -> Result<PState> {
        let g = opt!(self.f, nvmlDeviceGetPerformanceState);
        let mut p = PState::PstateUnknown;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetPerformanceState",
                g(self.handle, &mut p),
            )?;
        }
        Ok(p)
    }

    // ── Clocks ──────────────────────────────────────────────────────────────

    /// Current clock of domain `ty`, in MHz (`nvmlDeviceGetClockInfo`).
    pub fn clock_mhz(&self, ty: ClockType) -> Result<u32> {
        self.clock_query(
            "nvmlDeviceGetClockInfo",
            opt!(self.f, nvmlDeviceGetClockInfo),
            ty,
        )
    }

    /// Maximum clock of domain `ty`, in MHz (`nvmlDeviceGetMaxClockInfo`).
    pub fn max_clock_mhz(&self, ty: ClockType) -> Result<u32> {
        self.clock_query(
            "nvmlDeviceGetMaxClockInfo",
            opt!(self.f, nvmlDeviceGetMaxClockInfo),
            ty,
        )
    }

    /// Clock of domain `ty` selected by `id` (current, application target,
    /// application default, customer boost max), in MHz
    /// (`nvmlDeviceGetClock`).
    pub fn clock_mhz_by_id(&self, ty: ClockType, id: ClockId) -> Result<u32> {
        let g = opt!(self.f, nvmlDeviceGetClock);
        let mut v: c_uint = 0;
        unsafe {
            check(self.f, "nvmlDeviceGetClock", g(self.handle, ty, id, &mut v))?;
        }
        Ok(v)
    }

    /// Application-clock target for domain `ty`, in MHz
    /// (`nvmlDeviceGetApplicationsClock`, deprecated in NVML 13.0).
    pub fn application_clock_mhz(&self, ty: ClockType) -> Result<u32> {
        self.clock_query(
            "nvmlDeviceGetApplicationsClock",
            opt!(self.f, nvmlDeviceGetApplicationsClock),
            ty,
        )
    }

    /// Default application-clock target for domain `ty`, in MHz
    /// (`nvmlDeviceGetDefaultApplicationsClock`, deprecated in NVML 13.0).
    pub fn default_application_clock_mhz(&self, ty: ClockType) -> Result<u32> {
        self.clock_query(
            "nvmlDeviceGetDefaultApplicationsClock",
            opt!(self.f, nvmlDeviceGetDefaultApplicationsClock),
            ty,
        )
    }

    /// Why the clocks are currently held below maximum
    /// (`nvmlDeviceGetCurrentClocksEventReasons`).
    pub fn throttle_reasons(&self) -> Result<ClocksEventReasons> {
        self.u64_query(
            "nvmlDeviceGetCurrentClocksEventReasons",
            opt!(self.f, nvmlDeviceGetCurrentClocksEventReasons),
        )
        .map(ClocksEventReasons)
    }

    /// Which clock-event reasons this device can report
    /// (`nvmlDeviceGetSupportedClocksEventReasons`).
    pub fn supported_throttle_reasons(&self) -> Result<ClocksEventReasons> {
        self.u64_query(
            "nvmlDeviceGetSupportedClocksEventReasons",
            opt!(self.f, nvmlDeviceGetSupportedClocksEventReasons),
        )
        .map(ClocksEventReasons)
    }

    // ── Utilization and memory ──────────────────────────────────────────────

    /// GPU and memory utilization over the last sample period
    /// (`nvmlDeviceGetUtilizationRates`).
    pub fn utilization(&self) -> Result<Utilization> {
        let g = opt!(self.f, nvmlDeviceGetUtilizationRates);
        let mut u = sys::nvmlUtilization_t::default();
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetUtilizationRates",
                g(self.handle, &mut u),
            )?;
        }
        Ok(Utilization {
            gpu: u.gpu,
            memory: u.memory,
        })
    }

    /// Framebuffer memory totals. Uses `nvmlDeviceGetMemoryInfo_v2` (which
    /// also reports driver-reserved memory) and falls back to
    /// `nvmlDeviceGetMemoryInfo`.
    pub fn memory_info(&self) -> Result<MemoryInfo> {
        if let Some(g) = self.f.nvmlDeviceGetMemoryInfo_v2 {
            let mut m = sys::nvmlMemory_v2_t {
                version: sys::nvmlMemory_v2,
                ..Default::default()
            };
            let r = unsafe { g(self.handle, &mut m) };
            if r.is_ok() {
                return Ok(MemoryInfo {
                    total: m.total,
                    reserved: Some(m.reserved),
                    free: m.free,
                    used: m.used,
                });
            }
            if r != NvmlReturn::ErrorNotSupported
                && r != NvmlReturn::ErrorFunctionNotFound
                && r != NvmlReturn::ErrorArgumentVersionMismatch
            {
                check(self.f, "nvmlDeviceGetMemoryInfo_v2", r)?;
            }
        }
        let g = opt!(self.f, nvmlDeviceGetMemoryInfo);
        let mut m = sys::nvmlMemory_t::default();
        unsafe {
            check(self.f, "nvmlDeviceGetMemoryInfo", g(self.handle, &mut m))?;
        }
        Ok(MemoryInfo {
            total: m.total,
            reserved: None,
            free: m.free,
            used: m.used,
        })
    }

    /// BAR1 aperture usage (`nvmlDeviceGetBAR1MemoryInfo`).
    pub fn bar1_memory(&self) -> Result<Bar1Memory> {
        let g = opt!(self.f, nvmlDeviceGetBAR1MemoryInfo);
        let mut b = sys::nvmlBAR1Memory_t::default();
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetBAR1MemoryInfo",
                g(self.handle, &mut b),
            )?;
        }
        Ok(Bar1Memory {
            total: b.bar1Total,
            free: b.bar1Free,
            used: b.bar1Used,
        })
    }

    // ── PCIe ────────────────────────────────────────────────────────────────

    /// Current and maximum PCIe link generation and width
    /// (`nvmlDeviceGetCurrPcieLinkGeneration` / `…Width`,
    /// `nvmlDeviceGetMaxPcieLinkGeneration` / `…Width`). The current link
    /// may train down when the GPU is idle.
    pub fn pcie_link(&self) -> Result<PcieLink> {
        Ok(PcieLink {
            current_gen: self.u32_query(
                "nvmlDeviceGetCurrPcieLinkGeneration",
                opt!(self.f, nvmlDeviceGetCurrPcieLinkGeneration),
            )?,
            current_width: self.u32_query(
                "nvmlDeviceGetCurrPcieLinkWidth",
                opt!(self.f, nvmlDeviceGetCurrPcieLinkWidth),
            )?,
            max_gen: self.u32_query(
                "nvmlDeviceGetMaxPcieLinkGeneration",
                opt!(self.f, nvmlDeviceGetMaxPcieLinkGeneration),
            )?,
            max_width: self.u32_query(
                "nvmlDeviceGetMaxPcieLinkWidth",
                opt!(self.f, nvmlDeviceGetMaxPcieLinkWidth),
            )?,
        })
    }

    /// PCIe throughput in KB/s over a ~20 ms window
    /// (`nvmlDeviceGetPcieThroughput`).
    pub fn pcie_throughput_kbps(&self, counter: PcieCounter) -> Result<u32> {
        let g = opt!(self.f, nvmlDeviceGetPcieThroughput);
        let mut v: c_uint = 0;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetPcieThroughput",
                g(self.handle, counter, &mut v),
            )?;
        }
        Ok(v)
    }

    /// Current PCIe link speed in Mbps per lane (`nvmlDeviceGetPcieSpeed`).
    pub fn pcie_speed_mbps(&self) -> Result<u32> {
        self.u32_query(
            "nvmlDeviceGetPcieSpeed",
            opt!(self.f, nvmlDeviceGetPcieSpeed),
        )
    }

    // ── ECC ─────────────────────────────────────────────────────────────────

    /// Current and pending ECC mode (`nvmlDeviceGetEccMode`).
    pub fn ecc_mode(&self) -> Result<PendingMode> {
        let g = opt!(self.f, nvmlDeviceGetEccMode);
        let mut cur = sys::nvmlEnableState_t::FeatureDisabled;
        let mut pend = sys::nvmlEnableState_t::FeatureDisabled;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetEccMode",
                g(self.handle, &mut cur, &mut pend),
            )?;
        }
        Ok(PendingMode {
            current: cur == sys::nvmlEnableState_t::FeatureEnabled,
            pending: pend == sys::nvmlEnableState_t::FeatureEnabled,
        })
    }

    /// Total ECC error count of type `kind` across all memory locations
    /// (`nvmlDeviceGetTotalEccErrors`).
    pub fn ecc_errors(&self, kind: MemoryErrorType, counter: EccCounterType) -> Result<u64> {
        let g = opt!(self.f, nvmlDeviceGetTotalEccErrors);
        let mut v: u64 = 0;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetTotalEccErrors",
                g(self.handle, kind, counter, &mut v),
            )?;
        }
        Ok(v)
    }

    /// ECC error count of type `kind` at one memory location
    /// (`nvmlDeviceGetMemoryErrorCounter`).
    pub fn memory_error_count(
        &self,
        kind: MemoryErrorType,
        counter: EccCounterType,
        location: MemoryLocation,
    ) -> Result<u64> {
        let g = opt!(self.f, nvmlDeviceGetMemoryErrorCounter);
        let mut v: u64 = 0;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetMemoryErrorCounter",
                g(self.handle, kind, counter, location, &mut v),
            )?;
        }
        Ok(v)
    }

    // ── NVLink and P2P ──────────────────────────────────────────────────────

    /// `true` if NVLink `link` is active (`nvmlDeviceGetNvLinkState`).
    /// Links are numbered `0..NVML_NVLINK_MAX_LINKS` (36).
    pub fn nvlink_state(&self, link: u32) -> Result<bool> {
        let g = opt!(self.f, nvmlDeviceGetNvLinkState);
        let mut s = sys::nvmlEnableState_t::FeatureDisabled;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetNvLinkState",
                g(self.handle, link, &mut s),
            )?;
        }
        Ok(s == sys::nvmlEnableState_t::FeatureEnabled)
    }

    /// NVLink version of `link` (`nvmlDeviceGetNvLinkVersion`).
    pub fn nvlink_version(&self, link: u32) -> Result<u32> {
        let g = opt!(self.f, nvmlDeviceGetNvLinkVersion);
        let mut v: c_uint = 0;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetNvLinkVersion",
                g(self.handle, link, &mut v),
            )?;
        }
        Ok(v)
    }

    /// PCI info of the device at the far end of `link`
    /// (`nvmlDeviceGetNvLinkRemotePciInfo_v2`).
    pub fn nvlink_remote_pci_info(&self, link: u32) -> Result<PciInfo> {
        let g = opt!(self.f, nvmlDeviceGetNvLinkRemotePciInfo_v2);
        let mut p = sys::nvmlPciInfo_t::default();
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetNvLinkRemotePciInfo_v2",
                g(self.handle, link, &mut p),
            )?;
        }
        Ok(PciInfo::from(&p))
    }

    /// Raw capability value of `link` for `cap`; non-zero means supported
    /// (`nvmlDeviceGetNvLinkCapability`).
    pub fn nvlink_capability(&self, link: u32, cap: NvLinkCapability) -> Result<u32> {
        let g = opt!(self.f, nvmlDeviceGetNvLinkCapability);
        let mut v: c_uint = 0;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetNvLinkCapability",
                g(self.handle, link, cap, &mut v),
            )?;
        }
        Ok(v)
    }

    /// Peer-to-peer capability `cap` (read, write, atomics, NVLink, PCI)
    /// between this device and `other` (`nvmlDeviceGetP2PStatus`).
    pub fn p2p_status(&self, other: &NvmlDevice, cap: P2pCap) -> Result<P2pStatus> {
        let g = opt!(self.f, nvmlDeviceGetP2PStatus);
        let mut s = P2pStatus::Unknown;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetP2PStatus",
                g(self.handle, other.handle, cap, &mut s),
            )?;
        }
        Ok(s)
    }

    /// The closest common ancestor on the PCIe/NUMA path between this device
    /// and `other` (`nvmlDeviceGetTopologyCommonAncestor`) — the level
    /// `nvidia-smi topo -m` prints as `PIX` / `PXB` / `PHB` / `NODE` / `SYS`.
    ///
    /// NVML documents the call as Linux-only. Elsewhere this returns an
    /// `NVML_ERROR_NOT_SUPPORTED` error without calling into the driver, so
    /// [`NvmlError::is_not_supported`] is `true`; so it is when the driver
    /// does not export the entry point.
    pub fn topology_common_ancestor(&self, other: &NvmlDevice) -> Result<TopologyLevel> {
        const OP: &str = "nvmlDeviceGetTopologyCommonAncestor";
        let g = opt!(self.f, nvmlDeviceGetTopologyCommonAncestor);
        if !cfg!(target_os = "linux") {
            return Err(nvml_err(self.f, OP, NvmlReturn::ErrorNotSupported));
        }
        let mut level = TopologyLevel::System;
        unsafe {
            check(self.f, OP, g(self.handle, other.handle, &mut level))?;
        }
        Ok(level)
    }

    // ── Modes and processes ─────────────────────────────────────────────────

    /// Current and pending MIG mode (`nvmlDeviceGetMigMode`).
    pub fn mig_mode(&self) -> Result<PendingMode> {
        let g = opt!(self.f, nvmlDeviceGetMigMode);
        let (mut cur, mut pend): (c_uint, c_uint) = (0, 0);
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetMigMode",
                g(self.handle, &mut cur, &mut pend),
            )?;
        }
        Ok(PendingMode {
            current: cur == sys::NVML_DEVICE_MIG_ENABLE,
            pending: pend == sys::NVML_DEVICE_MIG_ENABLE,
        })
    }

    /// Compute mode (`nvmlDeviceGetComputeMode`).
    pub fn compute_mode(&self) -> Result<ComputeMode> {
        let g = opt!(self.f, nvmlDeviceGetComputeMode);
        let mut m = ComputeMode::Default;
        unsafe {
            check(self.f, "nvmlDeviceGetComputeMode", g(self.handle, &mut m))?;
        }
        Ok(m)
    }

    /// `true` if persistence mode is on (`nvmlDeviceGetPersistenceMode`;
    /// Linux only).
    pub fn persistence_mode(&self) -> Result<bool> {
        let g = opt!(self.f, nvmlDeviceGetPersistenceMode);
        let mut s = sys::nvmlEnableState_t::FeatureDisabled;
        unsafe {
            check(
                self.f,
                "nvmlDeviceGetPersistenceMode",
                g(self.handle, &mut s),
            )?;
        }
        Ok(s == sys::nvmlEnableState_t::FeatureEnabled)
    }

    /// Processes with a compute context on this device
    /// (`nvmlDeviceGetComputeRunningProcesses_v3`).
    pub fn compute_processes(&self) -> Result<Vec<ProcessInfo>> {
        let g = opt!(self.f, nvmlDeviceGetComputeRunningProcesses_v3);
        const OP: &str = "nvmlDeviceGetComputeRunningProcesses_v3";
        // The process list can grow between the sizing call and the fill
        // call; retry a few times with headroom.
        let mut cap: c_uint = 0;
        for _ in 0..4 {
            let mut infos = vec![sys::nvmlProcessInfo_t::default(); cap as usize];
            let mut count = cap;
            let ptr = if infos.is_empty() {
                std::ptr::null_mut()
            } else {
                infos.as_mut_ptr()
            };
            let r = unsafe { g(self.handle, &mut count, ptr) };
            if r.is_ok() {
                infos.truncate(count as usize);
                return Ok(infos.iter().map(ProcessInfo::from).collect());
            }
            if r != NvmlReturn::ErrorInsufficientSize {
                check(self.f, OP, r)?;
            }
            cap = count.saturating_add(8);
        }
        Err(nvml_err(self.f, OP, NvmlReturn::ErrorInsufficientSize))
    }

    // ── Setters (root / administrator) ──────────────────────────────────────

    /// Lock the GPU clock to `[min_mhz, max_mhz]`
    /// (`nvmlDeviceSetGpuLockedClocks`). Either both values are MHz, or both
    /// are [`CLOCK_LIMIT_TDP`] / [`CLOCK_LIMIT_UNLIMITED`]. Reverts on reboot
    /// or driver reload; undo with [`NvmlDevice::reset_locked_clocks`].
    pub fn set_locked_clocks(&self, min_mhz: u32, max_mhz: u32) -> Result<()> {
        let g = opt!(self.f, nvmlDeviceSetGpuLockedClocks);
        unsafe {
            check(
                self.f,
                "nvmlDeviceSetGpuLockedClocks",
                g(self.handle, min_mhz, max_mhz),
            )
        }
    }

    /// Undo [`NvmlDevice::set_locked_clocks`] (`nvmlDeviceResetGpuLockedClocks`).
    pub fn reset_locked_clocks(&self) -> Result<()> {
        self.unit(
            "nvmlDeviceResetGpuLockedClocks",
            opt!(self.f, nvmlDeviceResetGpuLockedClocks),
        )
    }

    /// Lock the memory clock to `[min_mhz, max_mhz]`
    /// (`nvmlDeviceSetMemoryLockedClocks`). Undo with
    /// [`NvmlDevice::reset_locked_memory_clocks`].
    pub fn set_locked_memory_clocks(&self, min_mhz: u32, max_mhz: u32) -> Result<()> {
        let g = opt!(self.f, nvmlDeviceSetMemoryLockedClocks);
        unsafe {
            check(
                self.f,
                "nvmlDeviceSetMemoryLockedClocks",
                g(self.handle, min_mhz, max_mhz),
            )
        }
    }

    /// Undo [`NvmlDevice::set_locked_memory_clocks`]
    /// (`nvmlDeviceResetMemoryLockedClocks`).
    pub fn reset_locked_memory_clocks(&self) -> Result<()> {
        self.unit(
            "nvmlDeviceResetMemoryLockedClocks",
            opt!(self.f, nvmlDeviceResetMemoryLockedClocks),
        )
    }

    /// Set application clocks (`nvmlDeviceSetApplicationsClocks`, deprecated
    /// in NVML 13.0 in favour of locked clocks). Undo with
    /// [`NvmlDevice::reset_application_clocks`].
    pub fn set_application_clocks(&self, mem_mhz: u32, graphics_mhz: u32) -> Result<()> {
        let g = opt!(self.f, nvmlDeviceSetApplicationsClocks);
        unsafe {
            check(
                self.f,
                "nvmlDeviceSetApplicationsClocks",
                g(self.handle, mem_mhz, graphics_mhz),
            )
        }
    }

    /// Restore default application clocks
    /// (`nvmlDeviceResetApplicationsClocks`, deprecated in NVML 13.0).
    pub fn reset_application_clocks(&self) -> Result<()> {
        self.unit(
            "nvmlDeviceResetApplicationsClocks",
            opt!(self.f, nvmlDeviceResetApplicationsClocks),
        )
    }

    /// Set the power-management limit in milliwatts, within
    /// [`NvmlDevice::power_limit_constraints_mw`]
    /// (`nvmlDeviceSetPowerManagementLimit`). Not persistent across reboots
    /// or driver unloads.
    pub fn set_power_limit_mw(&self, limit_mw: u32) -> Result<()> {
        let g = opt!(self.f, nvmlDeviceSetPowerManagementLimit);
        unsafe {
            check(
                self.f,
                "nvmlDeviceSetPowerManagementLimit",
                g(self.handle, limit_mw),
            )
        }
    }

    /// Request ECC on or off (`nvmlDeviceSetEccMode`). The change is
    /// *pending* until the next reboot; see [`NvmlDevice::ecc_mode`].
    pub fn set_ecc_mode(&self, enabled: bool) -> Result<()> {
        let g = opt!(self.f, nvmlDeviceSetEccMode);
        unsafe {
            check(
                self.f,
                "nvmlDeviceSetEccMode",
                g(self.handle, enable_state(enabled)),
            )
        }
    }

    /// Turn persistence mode on or off (`nvmlDeviceSetPersistenceMode`;
    /// Linux only).
    pub fn set_persistence_mode(&self, enabled: bool) -> Result<()> {
        let g = opt!(self.f, nvmlDeviceSetPersistenceMode);
        unsafe {
            check(
                self.f,
                "nvmlDeviceSetPersistenceMode",
                g(self.handle, enable_state(enabled)),
            )
        }
    }

    /// Set the compute mode (`nvmlDeviceSetComputeMode`).
    pub fn set_compute_mode(&self, mode: ComputeMode) -> Result<()> {
        let g = opt!(self.f, nvmlDeviceSetComputeMode);
        unsafe { check(self.f, "nvmlDeviceSetComputeMode", g(self.handle, mode)) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uuid_formatting_matches_nvml() {
        let b = [
            0xa5, 0x95, 0x45, 0x77, 0xc8, 0x9a, 0x93, 0x39, 0x62, 0x90, 0xf5, 0x16, 0x40, 0x99,
            0xfa, 0x49,
        ];
        assert_eq!(
            format_gpu_uuid(&b),
            "GPU-a5954577-c89a-9339-6290-f5164099fa49"
        );
    }

    #[test]
    fn clocks_event_reasons_names() {
        let r = ClocksEventReasons::GPU_IDLE | ClocksEventReasons::SW_POWER_CAP;
        assert_eq!(r.names(), vec!["GpuIdle", "SwPowerCap"]);
        assert!(ClocksEventReasons::ALL.contains(ClocksEventReasons::RELIABILITY));
        assert_eq!(ClocksEventReasons::ALL.names().len(), 11);
    }

    #[test]
    fn missing_symbol_is_not_supported() {
        let e = NvmlError::FunctionNotFound { symbol: "x" };
        assert!(e.is_not_supported());
        assert!(!e.is_no_permission());
    }
}
