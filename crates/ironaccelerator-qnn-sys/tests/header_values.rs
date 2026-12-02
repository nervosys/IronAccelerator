//! Pins the hand-written QNN FFI against Qualcomm's QNN API headers
//! (`QnnCommon.h`, `QnnTypes.h`, `QnnInterface.h`, `QnnGraph.h`) as published
//! in github.com/qualcomm/geniex-qairt-plugin `qnn-api/include/` @ 7af06c4
//! (`QNN_SDK_BUILD_ID` v2.51.0.260929181845, `QNN_API_VERSION` 2.40.0).
//!
//! No Qualcomm NPU is available, so this is the only check the bindings get.
//! Every number below was read from those headers.

use core::mem::{offset_of, size_of};
use iron_qnn_sys::qnn::*;

#[test]
fn common_values() {
    assert_eq!(QNN_SUCCESS, 0);
    assert_eq!(QNN_API_VERSION_MAJOR, 2);
    assert_eq!(QNN_OPCONFIG_VERSION_1, 1);
    // QNN_GET_ERROR_CODE(h) == h & 0xFFFF
    assert_eq!(QNN_GET_ERROR_CODE(0xDEAD_0000_0000_0000), QNN_SUCCESS);
    assert_eq!(QNN_GET_ERROR_CODE(0x1234_0000_0000_03E9), 0x03E9);
    assert_eq!(size_of::<Qnn_ErrorHandle_t>(), 8); // uint64_t
    assert_eq!(size_of::<Qnn_ContextBinarySize_t>(), 8); // uint64_t
    assert_eq!(size_of::<QnnProperty_Key_t>(), 4); // uint32_t
}

#[test]
fn api_version_layout() {
    // Qnn_ApiVersion_t = { Qnn_Version_t core; Qnn_Version_t backend; },
    // Qnn_Version_t = { uint32_t major, minor, patch; }
    assert_eq!(size_of::<QnnApiVersion>(), 24);
    assert_eq!(offset_of!(QnnApiVersion, core_major), 0);
    assert_eq!(offset_of!(QnnApiVersion, core_patch), 8);
    assert_eq!(offset_of!(QnnApiVersion, backend_major), 12);
    assert_eq!(offset_of!(QnnApiVersion, backend_patch), 20);
    assert_eq!(size_of::<Qnn_NotifyStatus_t>(), 8);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn interface_header_layout() {
    // QnnInterface_t { uint32_t backendId; const char* providerName;
    //                  Qnn_ApiVersion_t apiVersion; union { QNN_INTERFACE_VER_TYPE ...; }; }
    assert_eq!(offset_of!(QnnInterface_t, backend_id), 0);
    assert_eq!(offset_of!(QnnInterface_t, provider_name), 8);
    assert_eq!(offset_of!(QnnInterface_t, api_version), 16);
    // The table is inline, not a pointer.
    assert_eq!(offset_of!(QnnInterface_t, core_api), 40);
}

/// Slot index of every modelled `QNN_INTERFACE_VER_TYPE` member, in header
/// order. Each slot is one function pointer.
#[test]
fn interface_table_slots() {
    let p = size_of::<usize>();
    macro_rules! slot {
        ($field:ident, $idx:expr) => {
            assert_eq!(
                offset_of!(QnnInterfaceV2, $field),
                $idx * p,
                stringify!($field)
            );
        };
    }
    slot!(property_hasCapability, 0);
    slot!(backend_create, 1);
    slot!(backend_setConfig, 2);
    slot!(backend_getApiVersion, 3);
    slot!(backend_getBuildId, 4);
    slot!(backend_registerOpPackage, 5);
    slot!(backend_getSupportedOperations, 6);
    slot!(backend_validateOpConfig, 7);
    slot!(backend_free, 8);
    slot!(context_create, 9);
    slot!(context_setConfig, 10);
    slot!(context_getBinarySize, 11);
    slot!(context_getBinary, 12);
    slot!(context_createFromBinary, 13);
    slot!(context_free, 14);
    slot!(graph_create, 15);
    slot!(graph_createSubgraph, 16);
    slot!(graph_setConfig, 17);
    slot!(graph_addNode, 18);
    slot!(graph_finalize, 19);
    slot!(graph_retrieve, 20);
    slot!(graph_execute, 21);
    slot!(graph_executeAsync, 22);
    slot!(tensor_createContextTensor, 23);
    slot!(tensor_createGraphTensor, 24);
    slot!(log_create, 25);
    slot!(log_setLogLevel, 26);
    slot!(log_free, 27);
    slot!(profile_create, 28);
    slot!(profile_setConfig, 29);
    slot!(profile_getEvents, 30);
    slot!(profile_getSubEvents, 31);
    slot!(profile_getEventData, 32);
    slot!(profile_getExtendedEventData, 33);
    slot!(profile_free, 34);
    slot!(mem_register, 35);
    slot!(mem_deRegister, 36);
    slot!(device_getPlatformInfo, 37);
    slot!(device_freePlatformInfo, 38);
    slot!(device_getInfrastructure, 39);
    slot!(device_create, 40);
    slot!(device_setConfig, 41);
    slot!(device_getInfo, 42);
    slot!(device_free, 43);
    assert_eq!(size_of::<QnnInterfaceV2>(), 44 * p);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn op_config_layout() {
    assert_eq!(offset_of!(QnnOpConfigV1, name), 0);
    assert_eq!(offset_of!(QnnOpConfigV1, packageName), 8);
    assert_eq!(offset_of!(QnnOpConfigV1, typeName), 16);
    assert_eq!(offset_of!(QnnOpConfigV1, numOfParams), 24);
    assert_eq!(offset_of!(QnnOpConfigV1, params), 32);
    assert_eq!(offset_of!(QnnOpConfigV1, numOfInputs), 40);
    assert_eq!(offset_of!(QnnOpConfigV1, inputTensors), 48);
    assert_eq!(offset_of!(QnnOpConfigV1, numOfOutputs), 56);
    assert_eq!(offset_of!(QnnOpConfigV1, outputTensors), 64);
    assert_eq!(size_of::<QnnOpConfigV1>(), 72);
    assert_eq!(offset_of!(QnnOpConfig, version), 0);
    assert_eq!(offset_of!(QnnOpConfig, v1), 8);
    assert_eq!(size_of::<QnnOpConfig>(), 80);
}

/// Prototypes of the typed slots against `QnnInterface.h`.
#[test]
fn typed_slot_signatures() {
    use core::ffi::{c_char, c_void};
    type E = u64;
    type H = *mut c_void;
    fn sig<T>(_: fn(&QnnInterfaceV2) -> Option<T>) {}
    sig::<unsafe extern "C" fn(u32) -> E>(|i| i.property_hasCapability);
    sig::<unsafe extern "C" fn(H, *const *const QnnBackendConfig, *mut H) -> E>(|i| {
        i.backend_create
    });
    sig::<unsafe extern "C" fn(*mut QnnApiVersion) -> E>(|i| i.backend_getApiVersion);
    sig::<unsafe extern "C" fn(H) -> E>(|i| i.backend_free);
    sig::<unsafe extern "C" fn(H, H, *const *const c_void, *mut H) -> E>(|i| i.context_create);
    sig::<unsafe extern "C" fn(H, *mut u64) -> E>(|i| i.context_getBinarySize);
    sig::<unsafe extern "C" fn(H, *mut c_void, u64, *mut u64) -> E>(|i| i.context_getBinary);
    sig::<unsafe extern "C" fn(H, H, *const *const c_void, *const c_void, u64, *mut H, H) -> E>(
        |i| i.context_createFromBinary,
    );
    sig::<unsafe extern "C" fn(H, H) -> E>(|i| i.context_free);
    sig::<unsafe extern "C" fn(H, *const c_char, *const *const c_void, *mut H) -> E>(|i| {
        i.graph_create
    });
    sig::<unsafe extern "C" fn(H, QnnOpConfig) -> E>(|i| i.graph_addNode);
    sig::<unsafe extern "C" fn(H, H, H) -> E>(|i| i.graph_finalize);
    sig::<unsafe extern "C" fn(H, *const c_char, *mut H) -> E>(|i| i.graph_retrieve);
    sig::<unsafe extern "C" fn(H, *const QnnTensor, u32, *mut QnnTensor, u32, H, H) -> E>(|i| {
        i.graph_execute
    });
    sig::<
        unsafe extern "C" fn(
            H,
            *const QnnTensor,
            u32,
            *mut QnnTensor,
            u32,
            H,
            H,
            Option<unsafe extern "C" fn(*mut c_void, Qnn_NotifyStatus_t)>,
            *mut c_void,
        ) -> E,
    >(|i| i.graph_executeAsync);
    sig::<unsafe extern "C" fn(H, *mut QnnTensor) -> E>(|i| i.tensor_createContextTensor);
    sig::<unsafe extern "C" fn(H, *mut QnnTensor) -> E>(|i| i.tensor_createGraphTensor);
    sig::<unsafe extern "C" fn(H, *const *const c_void, *mut H) -> E>(|i| i.device_create);
    sig::<unsafe extern "C" fn(H) -> E>(|i| i.device_free);
}
