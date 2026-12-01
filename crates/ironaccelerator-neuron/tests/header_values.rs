//! Pins the hand-written Neuron runtime FFI against the AWS Neuron headers
//! `src/libnrt/include/nrt/{nrt.h,nrt_status.h,nrt_version.h}` in
//! github.com/aws-neuron/aws-neuron-sdk (master @ 9ffa3e8, `NRT_MAJOR_VERSION`
//! 2, `NRT_MINOR_VERSION` 0).
//!
//! No Inferentia / Trainium host is available, so this is the only check the
//! bindings get. Every number below was read from the headers.

use core::ffi::{c_char, c_void};
use core::mem::{offset_of, size_of};
use ironaccelerator_neuron::drv::*;

#[test]
fn nrt_status_and_framework_values() {
    assert_eq!(NRT_SUCCESS, 0);
    assert_eq!(NRT_FRAMEWORK_TYPE_INVALID, 0);
    assert_eq!(NRT_FRAMEWORK_TYPE_NO_FW, 1);
}

#[test]
fn nrt_version_layout() {
    assert_eq!(RT_VERSION_DETAIL_LEN, 128);
    assert_eq!(GIT_HASH_LEN, 64);
    assert_eq!(offset_of!(NrtVersion, rt_major), 0);
    assert_eq!(offset_of!(NrtVersion, rt_minor), 8);
    assert_eq!(offset_of!(NrtVersion, rt_patch), 16);
    assert_eq!(offset_of!(NrtVersion, rt_maintenance), 24);
    assert_eq!(offset_of!(NrtVersion, rt_detail), 32);
    assert_eq!(offset_of!(NrtVersion, git_hash), 160);
    assert_eq!(size_of::<NrtVersion>(), 224);
}

/// Each public fn-pointer type must coerce to the C prototype spelled out
/// with plain types; a wrong arity or argument type fails to compile.
#[test]
fn nrt_signatures() {
    type Status = u32; // NRT_STATUS (C enum, 32-bit)
    let _: fn(
        NrtLoadFn,
    ) -> unsafe extern "C" fn(
        *const c_void, // const void *neff_bytes
        usize,         // size_t size
        i32,           // int32_t vnc
        i32,           // int32_t vnc_count
        *mut *mut c_void,
    ) -> Status = |f| f;
    let _: fn(NrtUnloadFn) -> unsafe extern "C" fn(*mut c_void) -> Status = |f| f;
    let _: fn(
        NrtExecuteFn,
    ) -> unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> Status = |f| f;
    let _: fn(NrtAllocTensorSetFn) -> unsafe extern "C" fn(*mut *mut c_void) -> Status = |f| f;
    // void nrt_destroy_tensor_set(nrt_tensor_set_t **tensor_set);
    let _: fn(NrtDestroyTensorSetFn) -> unsafe extern "C" fn(*mut *mut c_void) = |f| f;
    let _: fn(
        NrtAddTensorToSetFn,
    ) -> unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void) -> Status = |f| f;
}
