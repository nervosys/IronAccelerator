//! `libnrt` loader. We need three symbols — `nrt_init`,
//! `nrt_get_total_nc_count`, and `nrt_get_version` — and a best-effort
//! read of the Neuron-specific env vars that AWS containers set.
//!
//! Every value, struct and signature here follows the AWS Neuron runtime
//! headers `nrt/nrt.h`, `nrt/nrt_status.h` and `nrt/nrt_version.h`
//! (github.com/aws-neuron/aws-neuron-sdk, `src/libnrt/include/nrt/`).
//!
//! `drop(sym)` on a `libloading::Symbol` ends the borrow on its Library;
//! Symbol doesn't impl Drop but the lifetime parameter does the work.

#![allow(clippy::drop_non_drop)]

use core::ffi::c_void;

use libloading::{Library, Symbol};
use once_cell::sync::OnceCell;

/// `NRT_STATUS` return code from the Neuron runtime.
pub type NrtStatus = u32;
/// Success status (`NRT_SUCCESS`).
pub const NRT_SUCCESS: NrtStatus = 0;

/// `nrt_framework_type_t`, the first argument of `nrt_init`.
pub type NrtFrameworkType = u32;
/// `NRT_FRAMEWORK_TYPE_INVALID`: rejected by `nrt_init`.
pub const NRT_FRAMEWORK_TYPE_INVALID: NrtFrameworkType = 0;
/// `NRT_FRAMEWORK_TYPE_NO_FW`: framework-less execution — what a direct
/// embedder like this crate passes.
pub const NRT_FRAMEWORK_TYPE_NO_FW: NrtFrameworkType = 1;

/// `RT_VERSION_DETAIL_LEN`: length of `nrt_version_t::rt_detail`.
pub const RT_VERSION_DETAIL_LEN: usize = 128;
/// `GIT_HASH_LEN`: length of `nrt_version_t::git_hash`.
pub const GIT_HASH_LEN: usize = 64;

/// Mirrors `nrt_version_t`, filled in by `nrt_get_version`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NrtVersion {
    /// `nrt_version_t::rt_major`.
    pub rt_major: u64,
    /// `nrt_version_t::rt_minor`.
    pub rt_minor: u64,
    /// `nrt_version_t::rt_patch`.
    pub rt_patch: u64,
    /// `nrt_version_t::rt_maintenance`.
    pub rt_maintenance: u64,
    /// `nrt_version_t::rt_detail`: NUL-terminated detail string.
    pub rt_detail: [core::ffi::c_char; RT_VERSION_DETAIL_LEN],
    /// `nrt_version_t::git_hash`: NUL-terminated build hash.
    pub git_hash: [core::ffi::c_char; GIT_HASH_LEN],
}

/// Opaque `nrt_model_t` handle.
pub type NrtModelHandle = *mut c_void;
/// Opaque `nrt_tensor_set_t` handle.
pub type NrtTensorSetHandle = *mut c_void;
/// Opaque `nrt_tensor_t` handle.
pub type NrtTensorHandle = *mut c_void;

/// Signature of `nrt_load`.
pub type NrtLoadFn = unsafe extern "C" fn(
    neff: *const c_void,
    neff_size: usize,
    vnc: i32,
    vnc_count: i32,
    model: *mut NrtModelHandle,
) -> NrtStatus;
/// Signature of `nrt_unload`.
pub type NrtUnloadFn = unsafe extern "C" fn(model: NrtModelHandle) -> NrtStatus;
/// Signature of `nrt_execute`.
pub type NrtExecuteFn = unsafe extern "C" fn(
    model: NrtModelHandle,
    input_set: NrtTensorSetHandle,
    output_set: NrtTensorSetHandle,
) -> NrtStatus;
/// Signature of `nrt_allocate_tensor_set`.
pub type NrtAllocTensorSetFn = unsafe extern "C" fn(out: *mut NrtTensorSetHandle) -> NrtStatus;
/// Signature of `nrt_destroy_tensor_set`. It takes the *address* of the set
/// handle and returns nothing.
pub type NrtDestroyTensorSetFn = unsafe extern "C" fn(set: *mut NrtTensorSetHandle);
/// Signature of `nrt_add_tensor_to_tensor_set`.
pub type NrtAddTensorToSetFn = unsafe extern "C" fn(
    set: NrtTensorSetHandle,
    name: *const core::ffi::c_char,
    tensor: NrtTensorHandle,
) -> NrtStatus;

type NrtInitFn = unsafe extern "C" fn(
    framework: NrtFrameworkType,
    fw_version: *const core::ffi::c_char,
    fal_version: *const core::ffi::c_char,
) -> NrtStatus;
type NrtGetTotalNcCountFn = unsafe extern "C" fn(count: *mut u32) -> NrtStatus;
type NrtGetVersionFn = unsafe extern "C" fn(ver: *mut NrtVersion, size: usize) -> NrtStatus;

static LIB: OnceCell<Option<Loaded>> = OnceCell::new();

/// Resolved `libnrt` state: core count, version, and optional entry points.
pub struct Loaded {
    _lib: Library,
    total_cores: u32,
    version: String,
    /// `nrt_load` entry point, if the library exports it.
    pub nrt_load: Option<NrtLoadFn>,
    /// `nrt_unload` entry point, if the library exports it.
    pub nrt_unload: Option<NrtUnloadFn>,
    /// `nrt_execute` entry point, if the library exports it.
    pub nrt_execute: Option<NrtExecuteFn>,
    /// `nrt_allocate_tensor_set` entry point, if the library exports it.
    pub nrt_alloc_tensor_set: Option<NrtAllocTensorSetFn>,
    /// `nrt_destroy_tensor_set` entry point, if the library exports it.
    pub nrt_destroy_tensor_set: Option<NrtDestroyTensorSetFn>,
    /// `nrt_add_tensor_to_tensor_set` entry point, if the library exports it.
    pub nrt_add_tensor_to_set: Option<NrtAddTensorToSetFn>,
}

unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}

#[cfg(any(target_os = "linux", target_os = "android"))]
const LIB_CANDIDATES: &[&str] = &[
    "libnrt.so.1",
    "libnrt.so",
    "/opt/aws/neuron/lib/libnrt.so.1",
];
#[cfg(not(any(target_os = "linux", target_os = "android")))]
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
            let init: Symbol<NrtInitFn> = match lib.get(b"nrt_init\0") {
                Ok(s) => s,
                Err(_) => continue,
            };
            // NRT_FRAMEWORK_TYPE_NO_FW with empty version strings is the
            // documented call for framework-less embedders (0 is INVALID).
            let empty = c"".as_ptr();
            if init(NRT_FRAMEWORK_TYPE_NO_FW, empty, empty) != NRT_SUCCESS {
                continue;
            }
            let count_fn: Symbol<NrtGetTotalNcCountFn> = match lib.get(b"nrt_get_total_nc_count\0")
            {
                Ok(s) => s,
                Err(_) => continue,
            };
            let mut count: u32 = 0;
            if count_fn(&mut count) != NRT_SUCCESS {
                continue;
            }
            let version = lib
                .get::<NrtGetVersionFn>(b"nrt_get_version\0")
                .ok()
                .and_then(|f| read_version(*f))
                .unwrap_or_default();
            drop(init);
            drop(count_fn);

            // Optional symbols — present on Neuron SDK 2.x but we don't
            // want to fail the whole backend if one is missing on an
            // older runtime.
            let nrt_load = lib.get::<NrtLoadFn>(b"nrt_load\0").ok().map(|s| *s);
            let nrt_unload = lib.get::<NrtUnloadFn>(b"nrt_unload\0").ok().map(|s| *s);
            let nrt_execute = lib.get::<NrtExecuteFn>(b"nrt_execute\0").ok().map(|s| *s);
            let nrt_alloc_tensor_set = lib
                .get::<NrtAllocTensorSetFn>(b"nrt_allocate_tensor_set\0")
                .ok()
                .map(|s| *s);
            let nrt_destroy_tensor_set = lib
                .get::<NrtDestroyTensorSetFn>(b"nrt_destroy_tensor_set\0")
                .ok()
                .map(|s| *s);
            let nrt_add_tensor_to_set = lib
                .get::<NrtAddTensorToSetFn>(b"nrt_add_tensor_to_tensor_set\0")
                .ok()
                .map(|s| *s);

            return Some(Loaded {
                _lib: lib,
                total_cores: count,
                version,
                nrt_load,
                nrt_unload,
                nrt_execute,
                nrt_alloc_tensor_set,
                nrt_destroy_tensor_set,
                nrt_add_tensor_to_set,
            });
        }
    }
    None
}

/// `nrt_get_version` fills an `nrt_version_t`; render it as
/// `major.minor.patch.maintenance`.
unsafe fn read_version(f: NrtGetVersionFn) -> Option<String> {
    let mut ver: NrtVersion = core::mem::zeroed();
    if f(&mut ver, core::mem::size_of::<NrtVersion>()) != NRT_SUCCESS {
        return None;
    }
    Some(format!(
        "{}.{}.{}.{}",
        ver.rt_major, ver.rt_minor, ver.rt_patch, ver.rt_maintenance
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Neuron hardware generation, inferred from instance type or runtime version.
pub enum NeuronGen {
    /// inf1 — first-gen Inferentia.
    Inf1,
    /// trn1 / inf2 — second-gen Trainium / Inferentia.
    Trn1,
    /// trn2 — third-gen Trainium.
    Trn2,
    /// Generation could not be determined.
    Unknown,
}

/// Returns `true` if `libnrt` loaded and initialised.
pub fn is_available() -> bool {
    loaded().is_some()
}

/// Total NeuronCores from `nrt_get_total_nc_count`, or `0` if `libnrt` is unavailable.
pub fn total_cores() -> u32 {
    loaded().map(|l| l.total_cores).unwrap_or(0)
}

/// Runtime version from `nrt_get_version` as
/// `major.minor.patch.maintenance`, if available (empty if the call failed).
pub fn version() -> Option<&'static str> {
    loaded().map(|l| l.version.as_str())
}

/// Best-effort generation detection from the `NEURON_INSTANCE_TYPE` env
/// hint (commonly set by AWS Deep Learning AMIs + containers); `Unknown`
/// without it.
///
/// The runtime version is deliberately *not* used: `libnrt` reports major
/// version 2 (`NRT_MAJOR_VERSION`) on inf2, trn1 and trn2 alike, so it says
/// nothing about the chip generation.
pub fn detect_generation() -> NeuronGen {
    if let Ok(t) = std::env::var("NEURON_INSTANCE_TYPE") {
        let t = t.to_ascii_lowercase();
        if t.starts_with("trn2") {
            return NeuronGen::Trn2;
        }
        if t.starts_with("trn1") || t.starts_with("inf2") {
            return NeuronGen::Trn1;
        }
        if t.starts_with("inf1") {
            return NeuronGen::Inf1;
        }
    }
    NeuronGen::Unknown
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::c_char;

    /// Private prototypes against `nrt.h` / `nrt_version.h`.
    #[test]
    fn private_signatures() {
        // NRT_STATUS nrt_init(nrt_framework_type_t, const char *fw_version, const char *fal_version);
        let _: fn(NrtInitFn) -> unsafe extern "C" fn(u32, *const c_char, *const c_char) -> u32 =
            |f| f;
        // NRT_STATUS nrt_get_total_nc_count(uint32_t *vnc_count);
        let _: fn(NrtGetTotalNcCountFn) -> unsafe extern "C" fn(*mut u32) -> u32 = |f| f;
        // NRT_STATUS nrt_get_version(nrt_version_t *ver, size_t size);
        let _: fn(NrtGetVersionFn) -> unsafe extern "C" fn(*mut NrtVersion, usize) -> u32 = |f| f;
    }

    #[test]
    fn generation_needs_env_hint() {
        if std::env::var_os("NEURON_INSTANCE_TYPE").is_none() {
            assert_eq!(detect_generation(), NeuronGen::Unknown);
        }
    }
}
