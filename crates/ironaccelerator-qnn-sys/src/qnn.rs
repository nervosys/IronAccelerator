//! QNN core FFI — provider interface discovery + the entry points
//! IronAccelerator actually drives.
//!
//! Every item here follows the QNN SDK headers (`QnnCommon.h`,
//! `QnnTypes.h`, `QnnInterface.h`, `QnnGraph.h`; QNN API 2.x).
//!
//! ## Provider pattern
//!
//! A QNN backend library (e.g. `libQnnHtp.so`) exports exactly one C symbol:
//! ```c
//! Qnn_ErrorHandle_t QnnInterface_getProviders(
//!     const QnnInterface_t*** providerList,
//!     uint32_t* numProviders);
//! ```
//! Each `QnnInterface_t` has a backend id, a name, an API version, and —
//! **inline, by value** — a large function-pointer table
//! (`QNN_INTERFACE_VER_TYPE`). We model the table's leading slots, in header
//! order, through `deviceFree`; later slots (signal, error, …) trail after
//! and are not declared.

use crate::loader::{sym, try_load, LoadError, LoaderResult};
use libloading::Library;
use std::ffi::{c_char, c_void};
use std::sync::{LazyLock, OnceLock};

// ── scalar typedefs ─────────────────────────────────────────────────────────

/// `Qnn_ErrorHandle_t`. Only the low 16 bits are the error code
/// ([`QNN_GET_ERROR_CODE`]); the high bits are reserved for internal tracking.
pub type Qnn_ErrorHandle_t = u64;
pub type Qnn_BackendHandle_t = *mut c_void;
pub type Qnn_ContextHandle_t = *mut c_void;
pub type Qnn_GraphHandle_t = *mut c_void;
pub type Qnn_DeviceHandle_t = *mut c_void;
pub type Qnn_ProfileHandle_t = *mut c_void;
pub type Qnn_LogHandle_t = *mut c_void;
pub type Qnn_SignalHandle_t = *mut c_void;
/// `Qnn_ContextBinarySize_t` — `uint64_t`, not `size_t`.
pub type Qnn_ContextBinarySize_t = u64;
/// `QnnProperty_Key_t`.
pub type QnnProperty_Key_t = u32;

pub const QNN_SUCCESS: Qnn_ErrorHandle_t = 0;

/// `QNN_API_VERSION_MAJOR`: the core API major version whose interface
/// table layout [`QnnInterfaceV2`] mirrors.
pub const QNN_API_VERSION_MAJOR: u32 = 2;

/// `QNN_GET_ERROR_CODE(errorHandle)`: the 16-bit error code inside a
/// `Qnn_ErrorHandle_t`. Compare this, not the whole handle, against
/// [`QNN_SUCCESS`].
#[inline]
pub const fn QNN_GET_ERROR_CODE(error_handle: Qnn_ErrorHandle_t) -> Qnn_ErrorHandle_t {
    error_handle & 0xFFFF
}

// ── versioned-interface header ──────────────────────────────────────────────

/// `Qnn_ApiVersion_t`: two `Qnn_Version_t { major, minor, patch }`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct QnnApiVersion {
    pub core_major: u32,
    pub core_minor: u32,
    pub core_patch: u32,
    pub backend_major: u32,
    pub backend_minor: u32,
    pub backend_patch: u32,
}

/// `QnnInterface_t`. The function table is a union member stored **inline**
/// after `apiVersion`, not a pointer. Its full size depends on the SDK the
/// backend was built with; [`QnnInterfaceV2`] declares only a prefix, so
/// never copy this struct out of the provider's memory.
#[repr(C)]
pub struct QnnInterface_t {
    pub backend_id: u32,
    pub provider_name: *const c_char,
    pub api_version: QnnApiVersion,
    /// `QNN_INTERFACE_VER_NAME`: the inline function table (prefix).
    pub core_api: QnnInterfaceV2,
}

/// A table slot this crate does not call. Cast to the header's prototype
/// before use. `None` when the backend leaves the slot NULL.
pub type QnnUntypedFn = Option<unsafe extern "C" fn()>;

/// `Qnn_NotifyStatus_t`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Qnn_NotifyStatus_t {
    pub error: Qnn_ErrorHandle_t,
}

/// `Qnn_NotifyFn_t`.
pub type Qnn_NotifyFn_t = unsafe extern "C" fn(notifyParam: *mut c_void, Qnn_NotifyStatus_t);

/// Leading slots of `QNN_INTERFACE_VER_TYPE` (v2.x), in header order, through
/// `deviceFree` (slot 43). Every slot is `Option`: backends may leave
/// unsupported entries NULL, and a NULL in a non-nullable Rust fn pointer is
/// undefined behaviour.
#[repr(C)]
pub struct QnnInterfaceV2 {
    pub property_hasCapability:
        Option<unsafe extern "C" fn(QnnProperty_Key_t) -> Qnn_ErrorHandle_t>,

    // ── Backend ────────────────────────────────────────────────────────────
    pub backend_create: Option<
        unsafe extern "C" fn(
            Qnn_LogHandle_t,
            *const *const QnnBackendConfig,
            *mut Qnn_BackendHandle_t,
        ) -> Qnn_ErrorHandle_t,
    >,
    pub backend_setConfig: Option<
        unsafe extern "C" fn(
            Qnn_BackendHandle_t,
            *const *const QnnBackendConfig,
        ) -> Qnn_ErrorHandle_t,
    >,
    pub backend_getApiVersion:
        Option<unsafe extern "C" fn(*mut QnnApiVersion) -> Qnn_ErrorHandle_t>,
    pub backend_getBuildId: QnnUntypedFn,
    pub backend_registerOpPackage: QnnUntypedFn,
    pub backend_getSupportedOperations: QnnUntypedFn,
    pub backend_validateOpConfig: QnnUntypedFn,
    pub backend_free: Option<unsafe extern "C" fn(Qnn_BackendHandle_t) -> Qnn_ErrorHandle_t>,

    // ── Context ────────────────────────────────────────────────────────────
    pub context_create: Option<
        unsafe extern "C" fn(
            Qnn_BackendHandle_t,
            Qnn_DeviceHandle_t,
            *const *const c_void,
            *mut Qnn_ContextHandle_t,
        ) -> Qnn_ErrorHandle_t,
    >,
    pub context_setConfig: QnnUntypedFn,
    pub context_getBinarySize: Option<
        unsafe extern "C" fn(
            Qnn_ContextHandle_t,
            *mut Qnn_ContextBinarySize_t,
        ) -> Qnn_ErrorHandle_t,
    >,
    pub context_getBinary: Option<
        unsafe extern "C" fn(
            Qnn_ContextHandle_t,
            *mut c_void,
            Qnn_ContextBinarySize_t,
            *mut Qnn_ContextBinarySize_t,
        ) -> Qnn_ErrorHandle_t,
    >,
    pub context_createFromBinary: Option<
        unsafe extern "C" fn(
            Qnn_BackendHandle_t,
            Qnn_DeviceHandle_t,
            *const *const c_void,
            *const c_void,
            Qnn_ContextBinarySize_t,
            *mut Qnn_ContextHandle_t,
            Qnn_ProfileHandle_t,
        ) -> Qnn_ErrorHandle_t,
    >,
    pub context_free:
        Option<unsafe extern "C" fn(Qnn_ContextHandle_t, Qnn_ProfileHandle_t) -> Qnn_ErrorHandle_t>,

    // ── Graph ──────────────────────────────────────────────────────────────
    pub graph_create: Option<
        unsafe extern "C" fn(
            Qnn_ContextHandle_t,
            *const c_char,
            *const *const c_void,
            *mut Qnn_GraphHandle_t,
        ) -> Qnn_ErrorHandle_t,
    >,
    pub graph_createSubgraph: QnnUntypedFn,
    pub graph_setConfig: QnnUntypedFn,
    /// `QnnGraph_addNode` takes the `Qnn_OpConfig_t` **by value**.
    pub graph_addNode:
        Option<unsafe extern "C" fn(Qnn_GraphHandle_t, QnnOpConfig) -> Qnn_ErrorHandle_t>,
    pub graph_finalize: Option<
        unsafe extern "C" fn(
            Qnn_GraphHandle_t,
            Qnn_ProfileHandle_t,
            Qnn_SignalHandle_t,
        ) -> Qnn_ErrorHandle_t,
    >,
    pub graph_retrieve: Option<
        unsafe extern "C" fn(
            Qnn_ContextHandle_t,
            *const c_char,
            *mut Qnn_GraphHandle_t,
        ) -> Qnn_ErrorHandle_t,
    >,
    pub graph_execute: Option<
        unsafe extern "C" fn(
            Qnn_GraphHandle_t,
            *const QnnTensor,
            u32,
            *mut QnnTensor,
            u32,
            Qnn_ProfileHandle_t,
            Qnn_SignalHandle_t,
        ) -> Qnn_ErrorHandle_t,
    >,
    pub graph_executeAsync: Option<
        unsafe extern "C" fn(
            Qnn_GraphHandle_t,
            *const QnnTensor,
            u32,
            *mut QnnTensor,
            u32,
            Qnn_ProfileHandle_t,
            Qnn_SignalHandle_t,
            Option<Qnn_NotifyFn_t>,
            *mut c_void,
        ) -> Qnn_ErrorHandle_t,
    >,

    // ── Tensor ─────────────────────────────────────────────────────────────
    pub tensor_createContextTensor:
        Option<unsafe extern "C" fn(Qnn_ContextHandle_t, *mut QnnTensor) -> Qnn_ErrorHandle_t>,
    pub tensor_createGraphTensor:
        Option<unsafe extern "C" fn(Qnn_GraphHandle_t, *mut QnnTensor) -> Qnn_ErrorHandle_t>,

    // ── Log / Profile / Mem (not called) ───────────────────────────────────
    pub log_create: QnnUntypedFn,
    pub log_setLogLevel: QnnUntypedFn,
    pub log_free: QnnUntypedFn,
    pub profile_create: QnnUntypedFn,
    pub profile_setConfig: QnnUntypedFn,
    pub profile_getEvents: QnnUntypedFn,
    pub profile_getSubEvents: QnnUntypedFn,
    pub profile_getEventData: QnnUntypedFn,
    pub profile_getExtendedEventData: QnnUntypedFn,
    pub profile_free: QnnUntypedFn,
    pub mem_register: QnnUntypedFn,
    pub mem_deRegister: QnnUntypedFn,

    // ── Device ─────────────────────────────────────────────────────────────
    pub device_getPlatformInfo: QnnUntypedFn,
    pub device_freePlatformInfo: QnnUntypedFn,
    /// `QnnDevice_getInfrastructure(const QnnDevice_Infrastructure_t*)`, where
    /// `QnnDevice_Infrastructure_t` is itself an opaque pointer.
    pub device_getInfrastructure:
        Option<unsafe extern "C" fn(*mut *const c_void) -> Qnn_ErrorHandle_t>,
    pub device_create: Option<
        unsafe extern "C" fn(
            Qnn_LogHandle_t,
            *const *const c_void,
            *mut Qnn_DeviceHandle_t,
        ) -> Qnn_ErrorHandle_t,
    >,
    pub device_setConfig: QnnUntypedFn,
    pub device_getInfo: QnnUntypedFn,
    pub device_free: Option<unsafe extern "C" fn(Qnn_DeviceHandle_t) -> Qnn_ErrorHandle_t>,
}

impl QnnInterfaceV2 {
    /// The function table of `iface`, if its core API major version is the
    /// one this layout mirrors ([`QNN_API_VERSION_MAJOR`]).
    ///
    /// # Safety
    /// `iface` must be a provider returned by `QnnInterface_getProviders`
    /// whose library stays loaded for the rest of the process.
    #[inline]
    pub unsafe fn from_iface(iface: &'static QnnInterface_t) -> Option<&'static QnnInterfaceV2> {
        (iface.api_version.core_major == QNN_API_VERSION_MAJOR).then_some(&iface.core_api)
    }
}

// ── config / op structs ─────────────────────────────────────────────────────

/// Opaque `QnnBackend_Config_t`; only ever passed by pointer.
#[repr(C)]
pub struct QnnBackendConfig {
    _private: [u8; 0],
}

/// `Qnn_OpConfigVersion_t::QNN_OPCONFIG_VERSION_1`.
pub const QNN_OPCONFIG_VERSION_1: u32 = 1;

/// `Qnn_OpConfigV1_t`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct QnnOpConfigV1 {
    pub name: *const c_char,
    pub packageName: *const c_char,
    pub typeName: *const c_char,
    pub numOfParams: u32,
    /// `Qnn_Param_t*` (not modelled; built by the caller).
    pub params: *mut c_void,
    pub numOfInputs: u32,
    pub inputTensors: *mut QnnTensor,
    pub numOfOutputs: u32,
    pub outputTensors: *mut QnnTensor,
}

/// `Qnn_OpConfig_t`: a version tag and a union whose only member is
/// [`QnnOpConfigV1`]. Passed **by value** to `QnnGraph_addNode`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct QnnOpConfig {
    /// `Qnn_OpConfigVersion_t`; [`QNN_OPCONFIG_VERSION_1`].
    pub version: u32,
    pub v1: QnnOpConfigV1,
}

/// `Qnn_Tensor_t` — versioned tagged union. Opaque: it is only ever passed
/// by pointer, and callers build the buffer with the right layout for the
/// SDK version on their machine.
#[repr(C)]
pub struct QnnTensor {
    _private: [u8; 0],
}

// ── entry point ─────────────────────────────────────────────────────────────

/// `QnnInterface_getProviders`. Sole exported symbol from every QNN backend
/// library; everything else comes from the returned function table.
pub type QnnInterface_getProviders_t =
    unsafe extern "C" fn(*mut *const *const QnnInterface_t, *mut u32) -> Qnn_ErrorHandle_t;

// ── per-target lazy loaders ─────────────────────────────────────────────────

/// Which QNN backend to load. Caller picks; IronAccelerator's safe wrapper
/// defaults to `Htp` with fallback to `Cpu` when no NPU is present.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Target {
    Htp,
    Gpu,
    Cpu,
    Dsp,
    Saver,
}

impl Target {
    pub fn libs(self) -> &'static [&'static str] {
        match self {
            Target::Htp => &["libQnnHtp.so", "QnnHtp.dll"],
            Target::Gpu => &["libQnnGpu.so", "QnnGpu.dll"],
            Target::Cpu => &["libQnnCpu.so", "QnnCpu.dll"],
            Target::Dsp => &["libQnnDsp.so", "QnnDsp.dll"],
            Target::Saver => &["libQnnSaver.so", "QnnSaver.dll"],
        }
    }
}

pub struct QnnFns {
    pub get_providers: QnnInterface_getProviders_t,
    /// Function table of the first v2.x provider; the safe wrapper calls
    /// through it.
    pub iface: &'static QnnInterfaceV2,
    pub provider_name: String,
    pub api_version: QnnApiVersion,
}

unsafe impl Send for QnnFns {}
unsafe impl Sync for QnnFns {}

fn load_for(target: Target) -> LoaderResult<(Library, QnnFns)> {
    let lib = try_load(target.libs())?;
    let get_providers: QnnInterface_getProviders_t =
        unsafe { sym(&lib, "qnn", "QnnInterface_getProviders")? };

    let mut providers: *const *const QnnInterface_t = std::ptr::null();
    let mut n: u32 = 0;
    let err = unsafe { get_providers(&mut providers, &mut n) };
    if QNN_GET_ERROR_CODE(err) != QNN_SUCCESS || providers.is_null() || n == 0 {
        return Err(LoadError::SymbolMissing {
            lib: "qnn",
            symbol: "QnnInterface_getProviders",
            err: format!("returned error {err} or empty provider list"),
        });
    }
    // First provider whose core API major version matches the table layout
    // we mirror. The version is read through a raw place so no reference to
    // a (possibly differently sized) foreign table is formed first.
    let iface_ptr = (0..n as usize)
        .map(|k| unsafe { *providers.add(k) })
        .find(|&p| {
            !p.is_null()
                && unsafe { core::ptr::addr_of!((*p).api_version.core_major).read() }
                    == QNN_API_VERSION_MAJOR
        })
        .ok_or(LoadError::SymbolMissing {
            lib: "qnn",
            symbol: "QnnInterface_getProviders",
            err: format!("no provider with core API major version {QNN_API_VERSION_MAJOR}"),
        })?;
    let iface: &'static QnnInterface_t = unsafe { &*iface_ptr };
    let v2 = unsafe { QnnInterfaceV2::from_iface(iface) }.ok_or(LoadError::SymbolMissing {
        lib: "qnn",
        symbol: "core_api",
        err: "provider core API version mismatch".into(),
    })?;

    let name = if iface.provider_name.is_null() {
        String::from("unknown")
    } else {
        unsafe { std::ffi::CStr::from_ptr(iface.provider_name) }
            .to_string_lossy()
            .into_owned()
    };

    Ok((
        lib,
        QnnFns {
            get_providers,
            iface: v2,
            provider_name: name,
            api_version: iface.api_version,
        },
    ))
}

// Keep each target's Library alive for the process lifetime.
static HTP: LazyLock<LoaderResult<(Library, QnnFns)>> = LazyLock::new(|| load_for(Target::Htp));
static GPU: LazyLock<LoaderResult<(Library, QnnFns)>> = LazyLock::new(|| load_for(Target::Gpu));
static CPU: LazyLock<LoaderResult<(Library, QnnFns)>> = LazyLock::new(|| load_for(Target::Cpu));
static DSP: LazyLock<LoaderResult<(Library, QnnFns)>> = LazyLock::new(|| load_for(Target::Dsp));

static HTP_FNS: OnceLock<Result<&'static QnnFns, LoadError>> = OnceLock::new();
static GPU_FNS: OnceLock<Result<&'static QnnFns, LoadError>> = OnceLock::new();
static CPU_FNS: OnceLock<Result<&'static QnnFns, LoadError>> = OnceLock::new();
static DSP_FNS: OnceLock<Result<&'static QnnFns, LoadError>> = OnceLock::new();

fn pick(
    slot: &'static OnceLock<Result<&'static QnnFns, LoadError>>,
    lib: &'static LazyLock<LoaderResult<(Library, QnnFns)>>,
) -> Result<&'static QnnFns, &'static LoadError> {
    match slot.get_or_init(|| match lib.as_ref() {
        Ok((_, fns)) => Ok(fns),
        Err(e) => Err(e.clone()),
    }) {
        Ok(fns) => Ok(fns),
        Err(e) => Err(e),
    }
}

pub fn fns(target: Target) -> Result<&'static QnnFns, &'static LoadError> {
    match target {
        Target::Htp => pick(&HTP_FNS, &HTP),
        Target::Gpu => pick(&GPU_FNS, &GPU),
        Target::Cpu => pick(&CPU_FNS, &CPU),
        Target::Dsp => pick(&DSP_FNS, &DSP),
        Target::Saver => Err(saver_err()),
    }
}

fn saver_err() -> &'static LoadError {
    static E: OnceLock<LoadError> = OnceLock::new();
    E.get_or_init(|| LoadError::LibraryNotFound {
        tried: vec!["saver".into()],
        last: "Saver target is offline-only".into(),
    })
}

pub fn is_available(target: Target) -> bool {
    fns(target).is_ok()
}
