//! PJRT C API bindings and safe wrappers for Google TPU / OpenXLA plugins.
//!
//! Every struct layout, slot index, and enum value follows OpenXLA's
//! `xla/pjrt/c/pjrt_c_api.h` and is pinned by `tests/header_values.rs`.
//!
//! Slot access checks `PJRT_Api::struct_size` before dereferencing a function
//! pointer, so older plugins with shorter tables report `Error::NotAvailable`
//! instead of reading past the end of the provider's struct.

use core::ffi::{c_char, c_int, c_void};
use core::mem::{offset_of, size_of};
use std::sync::Arc;

// ── Opaque PJRT handles ────────────────────────────────────────────────────

/// Opaque `PJRT_Extension_Base`.
#[repr(C)]
pub struct PjrtExtensionBase {
    /// Size of the extension struct in bytes.
    pub struct_size: usize,
    /// Extension type tag (`PJRT_Extension_Type`).
    pub type_: u32,
    /// Next extension in the singly-linked chain, or null.
    pub next: *mut PjrtExtensionBase,
}

/// Opaque `PJRT_Error`.
#[repr(C)]
pub struct PjrtError {
    _private: [u8; 0],
}
/// Opaque `PJRT_Event`.
#[repr(C)]
pub struct PjrtEvent {
    _private: [u8; 0],
}
/// Opaque `PJRT_Client`.
#[repr(C)]
pub struct PjrtClient {
    _private: [u8; 0],
}
/// Opaque `PJRT_Device`.
#[repr(C)]
pub struct PjrtDevice {
    _private: [u8; 0],
}
/// Opaque `PJRT_DeviceDescription`.
#[repr(C)]
pub struct PjrtDeviceDescription {
    _private: [u8; 0],
}
/// Opaque `PJRT_Memory`.
#[repr(C)]
pub struct PjrtMemory {
    _private: [u8; 0],
}
/// Opaque `PJRT_Executable`.
#[repr(C)]
pub struct PjrtExecutable {
    _private: [u8; 0],
}
/// Opaque `PJRT_LoadedExecutable`.
#[repr(C)]
pub struct PjrtLoadedExecutable {
    _private: [u8; 0],
}
/// Opaque `PJRT_Buffer`.
#[repr(C)]
pub struct PjrtBuffer {
    _private: [u8; 0],
}

/// Untyped slot placeholder in [`PjrtApi`] for entry points not called directly.
pub type PjrtUntypedFn = Option<unsafe extern "C" fn()>;

// ── Enums ──────────────────────────────────────────────────────────────────

/// `PJRT_Error_Code` (`xla/pjrt/c/pjrt_c_api.h`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PjrtErrorCode {
    /// `PJRT_Error_Code_OK` (0).
    Ok = 0,
    /// `PJRT_Error_Code_CANCELLED` (1).
    Cancelled = 1,
    /// `PJRT_Error_Code_UNKNOWN` (2).
    Unknown = 2,
    /// `PJRT_Error_Code_INVALID_ARGUMENT` (3).
    InvalidArgument = 3,
    /// `PJRT_Error_Code_DEADLINE_EXCEEDED` (4).
    DeadlineExceeded = 4,
    /// `PJRT_Error_Code_NOT_FOUND` (5).
    NotFound = 5,
    /// `PJRT_Error_Code_ALREADY_EXISTS` (6).
    AlreadyExists = 6,
    /// `PJRT_Error_Code_PERMISSION_DENIED` (7).
    PermissionDenied = 7,
    /// `PJRT_Error_Code_RESOURCE_EXHAUSTED` (8).
    ResourceExhausted = 8,
    /// `PJRT_Error_Code_FAILED_PRECONDITION` (9).
    FailedPrecondition = 9,
    /// `PJRT_Error_Code_ABORTED` (10).
    Aborted = 10,
    /// `PJRT_Error_Code_OUT_OF_RANGE` (11).
    OutOfRange = 11,
    /// `PJRT_Error_Code_UNIMPLEMENTED` (12).
    Unimplemented = 12,
    /// `PJRT_Error_Code_INTERNAL` (13).
    Internal = 13,
    /// `PJRT_Error_Code_UNAVAILABLE` (14).
    Unavailable = 14,
    /// `PJRT_Error_Code_DATA_LOSS` (15).
    DataLoss = 15,
    /// `PJRT_Error_Code_UNAUTHENTICATED` (16).
    Unauthenticated = 16,
}

/// `PJRT_Buffer_Type` (`xla/pjrt/c/pjrt_c_api.h`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PjrtBufferType {
    /// Invalid sentinel.
    Invalid = 0,
    /// Boolean predicate.
    Pred = 1,
    /// Signed 8-bit integer.
    S8 = 2,
    /// Signed 16-bit integer.
    S16 = 3,
    /// Signed 32-bit integer.
    S32 = 4,
    /// Signed 64-bit integer.
    S64 = 5,
    /// Unsigned 8-bit integer.
    U8 = 6,
    /// Unsigned 16-bit integer.
    U16 = 7,
    /// Unsigned 32-bit integer.
    U32 = 8,
    /// Unsigned 64-bit integer.
    U64 = 9,
    /// IEEE 754 FP16.
    F16 = 10,
    /// IEEE 754 FP32.
    F32 = 11,
    /// IEEE 754 FP64.
    F64 = 12,
    /// BFloat16.
    Bf16 = 13,
    /// Complex64.
    C64 = 14,
    /// Complex128.
    C128 = 15,
    /// FP8 E5M2.
    F8E5M2 = 16,
    /// FP8 E4M3FN.
    F8E4M3Fn = 17,
}

/// `PJRT_HostBufferSemantics` (`xla/pjrt/c/pjrt_c_api.h`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PjrtHostBufferSemantics {
    /// Runtime copies synchronously before returning.
    ImmutableOnlyDuringCall = 0,
    /// Caller keeps buffer alive until `done_with_host_buffer` fires.
    ImmutableUntilTransferCompletes = 1,
    /// Zero-copy immutable host buffer alias.
    ImmutableZeroCopy = 2,
    /// Zero-copy mutable host buffer alias.
    MutableZeroCopy = 3,
}

// ── Version + Args structs ─────────────────────────────────────────────────

/// `PJRT_Api_Version`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PjrtApiVersion {
    /// Struct size in bytes.
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// API major version.
    pub major_version: c_int,
    /// API minor version.
    pub minor_version: c_int,
}

/// `PJRT_Error_Destroy_Args`.
#[repr(C)]
pub struct PjrtErrorDestroyArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Error to destroy.
    pub error: *mut PjrtError,
}

/// `PJRT_Error_Message_Args`.
#[repr(C)]
pub struct PjrtErrorMessageArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Error to inspect.
    pub error: *const PjrtError,
    /// Output message bytes (owned by `error`).
    pub message: *const c_char,
    /// Output message byte length.
    pub message_size: usize,
}

/// `PJRT_Error_GetCode_Args`.
#[repr(C)]
pub struct PjrtErrorGetCodeArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Error to inspect.
    pub error: *const PjrtError,
    /// Output error code (`PJRT_Error_Code` raw value).
    pub code: u32,
}

/// `PJRT_Plugin_Initialize_Args`.
#[repr(C)]
pub struct PjrtPluginInitializeArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
}

/// `PJRT_Event_Destroy_Args`.
#[repr(C)]
pub struct PjrtEventDestroyArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Event to destroy.
    pub event: *mut PjrtEvent,
}

/// `PJRT_Event_Await_Args`.
#[repr(C)]
pub struct PjrtEventAwaitArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Event to await.
    pub event: *mut PjrtEvent,
}

/// `PJRT_Client_Create_Args`.
#[repr(C)]
pub struct PjrtClientCreateArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Optional `PJRT_NamedValue*` array.
    pub create_options: *const c_void,
    /// Number of entries in `create_options`.
    pub num_options: usize,
    /// Optional distributed KV-get callback.
    pub kv_get_callback: *const c_void,
    /// User arg for `kv_get_callback`.
    pub kv_get_user_arg: *mut c_void,
    /// Optional distributed KV-put callback.
    pub kv_put_callback: *const c_void,
    /// User arg for `kv_put_callback`.
    pub kv_put_user_arg: *mut c_void,
    /// Output created client handle.
    pub client: *mut PjrtClient,
    /// Optional distributed KV-try-get callback.
    pub kv_try_get_callback: *const c_void,
    /// User arg for `kv_try_get_callback`.
    pub kv_try_get_user_arg: *mut c_void,
}

/// `PJRT_Client_Destroy_Args`.
#[repr(C)]
pub struct PjrtClientDestroyArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Client to destroy.
    pub client: *mut PjrtClient,
}

/// `PJRT_Client_PlatformName_Args`.
#[repr(C)]
pub struct PjrtClientPlatformNameArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Client handle.
    pub client: *mut PjrtClient,
    /// Output platform name pointer (owned by client).
    pub platform_name: *const c_char,
    /// Output platform name length.
    pub platform_name_size: usize,
}

/// `PJRT_Client_Devices_Args`.
#[repr(C)]
pub struct PjrtClientDevicesArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Client handle.
    pub client: *mut PjrtClient,
    /// Output device pointer array.
    pub devices: *const *mut PjrtDevice,
    /// Number of devices in `devices`.
    pub num_devices: usize,
}

/// `PJRT_Client_AddressableDevices_Args`.
#[repr(C)]
pub struct PjrtClientAddressableDevicesArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Client handle.
    pub client: *mut PjrtClient,
    /// Output addressable device pointer array.
    pub addressable_devices: *const *mut PjrtDevice,
    /// Number of addressable devices.
    pub num_addressable_devices: usize,
}

/// `PJRT_Program`.
#[repr(C)]
pub struct PjrtProgram {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Serialised program bytes (MLIR / StableHLO or HLO proto).
    pub code: *mut c_char,
    /// Byte length of `code`.
    pub code_size: usize,
    /// Format tag (`"mlir"`, `"hlo"`, `"hlo_with_config"`).
    pub format: *const c_char,
    /// Byte length of `format`.
    pub format_size: usize,
}

/// `PJRT_Client_Compile_Args`.
#[repr(C)]
pub struct PjrtClientCompileArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Client handle.
    pub client: *mut PjrtClient,
    /// Program to compile.
    pub program: *const PjrtProgram,
    /// Serialised `CompileOptionsProto` bytes (may be null/empty).
    pub compile_options: *const c_char,
    /// Byte length of `compile_options`.
    pub compile_options_size: usize,
    /// Output compiled executable.
    pub executable: *mut PjrtLoadedExecutable,
}

/// `PJRT_Client_BufferFromHostBuffer_Args`.
#[repr(C)]
pub struct PjrtClientBufferFromHostBufferArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Client handle.
    pub client: *mut PjrtClient,
    /// Host data pointer.
    pub data: *const c_void,
    /// Element type (`PJRT_Buffer_Type`).
    pub type_: PjrtBufferType,
    /// Dimension sizes array.
    pub dims: *const i64,
    /// Number of dimensions.
    pub num_dims: usize,
    /// Optional byte strides array.
    pub byte_strides: *const i64,
    /// Number of byte strides (0 for dense major-to-minor).
    pub num_byte_strides: usize,
    /// Transfer semantics (`PJRT_HostBufferSemantics`).
    pub host_buffer_semantics: PjrtHostBufferSemantics,
    /// Target device handle.
    pub device: *mut PjrtDevice,
    /// Optional target memory space (null to use device default).
    pub memory: *mut PjrtMemory,
    /// Optional device layout (null for dense default).
    pub device_layout: *mut c_void,
    /// Output event signalling when host memory may be released.
    pub done_with_host_buffer: *mut PjrtEvent,
    /// Output device buffer handle.
    pub buffer: *mut PjrtBuffer,
}

/// `PJRT_Device_GetDescription_Args`.
#[repr(C)]
pub struct PjrtDeviceGetDescriptionArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Device handle.
    pub device: *mut PjrtDevice,
    /// Output description handle.
    pub device_description: *mut PjrtDeviceDescription,
}

/// `PJRT_DeviceDescription_Id_Args`.
#[repr(C)]
pub struct PjrtDeviceDescriptionIdArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Device description handle.
    pub device_description: *mut PjrtDeviceDescription,
    /// Output global device ID.
    pub id: c_int,
}

/// `PJRT_DeviceDescription_Kind_Args`.
#[repr(C)]
pub struct PjrtDeviceDescriptionKindArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Device description handle.
    pub device_description: *mut PjrtDeviceDescription,
    /// Output device kind string (owned by device).
    pub device_kind: *const c_char,
    /// Output device kind byte length.
    pub device_kind_size: usize,
}

/// `PJRT_LoadedExecutable_Destroy_Args`.
#[repr(C)]
pub struct PjrtLoadedExecutableDestroyArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Executable to destroy.
    pub executable: *mut PjrtLoadedExecutable,
}

/// `PJRT_ExecuteOptions` (prefix through `launch_id`, ABI-compatible via `struct_size`).
#[repr(C)]
pub struct PjrtExecuteOptions {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Send callbacks list (null when unused).
    pub send_callbacks: *mut *mut c_void,
    /// Recv callbacks list (null when unused).
    pub recv_callbacks: *mut *mut c_void,
    /// Number of send ops.
    pub num_send_ops: usize,
    /// Number of recv ops.
    pub num_recv_ops: usize,
    /// Launch ID (0 if unused).
    pub launch_id: c_int,
}

/// `PJRT_LoadedExecutable_Execute_Args`.
#[repr(C)]
pub struct PjrtLoadedExecutableExecuteArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Loaded executable handle.
    pub executable: *mut PjrtLoadedExecutable,
    /// Execution options.
    pub options: *mut PjrtExecuteOptions,
    /// Input buffer lists `[num_devices][num_args]`.
    pub argument_lists: *const *const *mut PjrtBuffer,
    /// Number of devices to execute on.
    pub num_devices: usize,
    /// Number of input buffers per device.
    pub num_args: usize,
    /// Output buffer lists `[num_devices][num_outputs]`.
    pub output_lists: *const *mut *mut PjrtBuffer,
    /// Optional per-device completion events `[num_devices]`.
    pub device_complete_events: *mut *mut PjrtEvent,
    /// Optional single device override (null to use compile-time assignment).
    pub execute_device: *mut PjrtDevice,
}

/// `PJRT_Buffer_Destroy_Args`.
#[repr(C)]
pub struct PjrtBufferDestroyArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Buffer to destroy.
    pub buffer: *mut PjrtBuffer,
}

/// `PJRT_Buffer_ToHostBuffer_Args`.
#[repr(C)]
pub struct PjrtBufferToHostBufferArgs {
    /// Struct size (`size_of::<Self>()`).
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Source device buffer.
    pub src: *mut PjrtBuffer,
    /// Optional host layout (null for default).
    pub host_layout: *mut c_void,
    /// Destination host pointer (null to query required byte size).
    pub dst: *mut c_void,
    /// Destination size in bytes (in/out).
    pub dst_size: usize,
    /// Output completion event.
    pub event: *mut PjrtEvent,
}

// ── PJRT_Api function table ────────────────────────────────────────────────

/// Prefix of OpenXLA's `PJRT_Api` table in exact header order through
/// `PJRT_Buffer_ToHostBuffer`.
///
/// Never copy this struct by value out of plugin memory; always inspect
/// `struct_size` before reading a slot.
#[repr(C)]
#[allow(non_snake_case)]
pub struct PjrtApi {
    /// Total byte size of the plugin's `PJRT_Api` struct.
    pub struct_size: usize,
    /// Extension chain pointer.
    pub extension_start: *mut PjrtExtensionBase,
    /// Major/minor PJRT C API version.
    pub pjrt_api_version: PjrtApiVersion,

    // ── Error ──────────────────────────────────────────────────────────────
    /// `PJRT_Error_Destroy`.
    pub PJRT_Error_Destroy: Option<unsafe extern "C" fn(*mut PjrtErrorDestroyArgs)>,
    /// `PJRT_Error_Message`.
    pub PJRT_Error_Message: Option<unsafe extern "C" fn(*mut PjrtErrorMessageArgs)>,
    /// `PJRT_Error_GetCode`.
    pub PJRT_Error_GetCode:
        Option<unsafe extern "C" fn(*mut PjrtErrorGetCodeArgs) -> *mut PjrtError>,

    // ── Plugin ─────────────────────────────────────────────────────────────
    /// `PJRT_Plugin_Initialize`.
    pub PJRT_Plugin_Initialize:
        Option<unsafe extern "C" fn(*mut PjrtPluginInitializeArgs) -> *mut PjrtError>,
    /// `PJRT_Plugin_Attributes`.
    pub PJRT_Plugin_Attributes: PjrtUntypedFn,

    // ── Event ──────────────────────────────────────────────────────────────
    /// `PJRT_Event_Destroy`.
    pub PJRT_Event_Destroy:
        Option<unsafe extern "C" fn(*mut PjrtEventDestroyArgs) -> *mut PjrtError>,
    /// `PJRT_Event_IsReady`.
    pub PJRT_Event_IsReady: PjrtUntypedFn,
    /// `PJRT_Event_Error`.
    pub PJRT_Event_Error: PjrtUntypedFn,
    /// `PJRT_Event_Await`.
    pub PJRT_Event_Await: Option<unsafe extern "C" fn(*mut PjrtEventAwaitArgs) -> *mut PjrtError>,
    /// `PJRT_Event_OnReady`.
    pub PJRT_Event_OnReady: PjrtUntypedFn,

    // ── Client ─────────────────────────────────────────────────────────────
    /// `PJRT_Client_Create`.
    pub PJRT_Client_Create:
        Option<unsafe extern "C" fn(*mut PjrtClientCreateArgs) -> *mut PjrtError>,
    /// `PJRT_Client_Destroy`.
    pub PJRT_Client_Destroy:
        Option<unsafe extern "C" fn(*mut PjrtClientDestroyArgs) -> *mut PjrtError>,
    /// `PJRT_Client_PlatformName`.
    pub PJRT_Client_PlatformName:
        Option<unsafe extern "C" fn(*mut PjrtClientPlatformNameArgs) -> *mut PjrtError>,
    /// `PJRT_Client_ProcessIndex`.
    pub PJRT_Client_ProcessIndex: PjrtUntypedFn,
    /// `PJRT_Client_PlatformVersion`.
    pub PJRT_Client_PlatformVersion: PjrtUntypedFn,
    /// `PJRT_Client_Devices`.
    pub PJRT_Client_Devices:
        Option<unsafe extern "C" fn(*mut PjrtClientDevicesArgs) -> *mut PjrtError>,
    /// `PJRT_Client_AddressableDevices`.
    pub PJRT_Client_AddressableDevices:
        Option<unsafe extern "C" fn(*mut PjrtClientAddressableDevicesArgs) -> *mut PjrtError>,
    /// `PJRT_Client_LookupDevice`.
    pub PJRT_Client_LookupDevice: PjrtUntypedFn,
    /// `PJRT_Client_LookupAddressableDevice`.
    pub PJRT_Client_LookupAddressableDevice: PjrtUntypedFn,
    /// `PJRT_Client_AddressableMemories`.
    pub PJRT_Client_AddressableMemories: PjrtUntypedFn,
    /// `PJRT_Client_Compile`.
    pub PJRT_Client_Compile:
        Option<unsafe extern "C" fn(*mut PjrtClientCompileArgs) -> *mut PjrtError>,
    /// `PJRT_Client_DefaultDeviceAssignment`.
    pub PJRT_Client_DefaultDeviceAssignment: PjrtUntypedFn,
    /// `PJRT_Client_BufferFromHostBuffer`.
    pub PJRT_Client_BufferFromHostBuffer:
        Option<unsafe extern "C" fn(*mut PjrtClientBufferFromHostBufferArgs) -> *mut PjrtError>,

    // ── DeviceDescription ──────────────────────────────────────────────────
    /// `PJRT_DeviceDescription_Id`.
    pub PJRT_DeviceDescription_Id:
        Option<unsafe extern "C" fn(*mut PjrtDeviceDescriptionIdArgs) -> *mut PjrtError>,
    /// `PJRT_DeviceDescription_ProcessIndex`.
    pub PJRT_DeviceDescription_ProcessIndex: PjrtUntypedFn,
    /// `PJRT_DeviceDescription_Attributes`.
    pub PJRT_DeviceDescription_Attributes: PjrtUntypedFn,
    /// `PJRT_DeviceDescription_Kind`.
    pub PJRT_DeviceDescription_Kind:
        Option<unsafe extern "C" fn(*mut PjrtDeviceDescriptionKindArgs) -> *mut PjrtError>,
    /// `PJRT_DeviceDescription_DebugString`.
    pub PJRT_DeviceDescription_DebugString: PjrtUntypedFn,
    /// `PJRT_DeviceDescription_ToString`.
    pub PJRT_DeviceDescription_ToString: PjrtUntypedFn,

    // ── Device ─────────────────────────────────────────────────────────────
    /// `PJRT_Device_GetDescription`.
    pub PJRT_Device_GetDescription:
        Option<unsafe extern "C" fn(*mut PjrtDeviceGetDescriptionArgs) -> *mut PjrtError>,
    /// `PJRT_Device_IsAddressable`.
    pub PJRT_Device_IsAddressable: PjrtUntypedFn,
    /// `PJRT_Device_LocalHardwareId`.
    pub PJRT_Device_LocalHardwareId: PjrtUntypedFn,
    /// `PJRT_Device_AddressableMemories`.
    pub PJRT_Device_AddressableMemories: PjrtUntypedFn,
    /// `PJRT_Device_DefaultMemory`.
    pub PJRT_Device_DefaultMemory: PjrtUntypedFn,
    /// `PJRT_Device_MemoryStats`.
    pub PJRT_Device_MemoryStats: PjrtUntypedFn,

    // ── Memory ─────────────────────────────────────────────────────────────
    /// `PJRT_Memory_Id`.
    pub PJRT_Memory_Id: PjrtUntypedFn,
    /// `PJRT_Memory_Kind`.
    pub PJRT_Memory_Kind: PjrtUntypedFn,
    /// `PJRT_Memory_DebugString`.
    pub PJRT_Memory_DebugString: PjrtUntypedFn,
    /// `PJRT_Memory_ToString`.
    pub PJRT_Memory_ToString: PjrtUntypedFn,
    /// `PJRT_Memory_AddressableByDevices`.
    pub PJRT_Memory_AddressableByDevices: PjrtUntypedFn,

    // ── Executable ─────────────────────────────────────────────────────────
    /// `PJRT_Executable_Destroy`.
    pub PJRT_Executable_Destroy: PjrtUntypedFn,
    /// `PJRT_Executable_Name`.
    pub PJRT_Executable_Name: PjrtUntypedFn,
    /// `PJRT_Executable_NumReplicas`.
    pub PJRT_Executable_NumReplicas: PjrtUntypedFn,
    /// `PJRT_Executable_NumPartitions`.
    pub PJRT_Executable_NumPartitions: PjrtUntypedFn,
    /// `PJRT_Executable_NumOutputs`.
    pub PJRT_Executable_NumOutputs: PjrtUntypedFn,
    /// `PJRT_Executable_SizeOfGeneratedCodeInBytes`.
    pub PJRT_Executable_SizeOfGeneratedCodeInBytes: PjrtUntypedFn,
    /// `PJRT_Executable_GetCostAnalysis`.
    pub PJRT_Executable_GetCostAnalysis: PjrtUntypedFn,
    /// `PJRT_Executable_OutputMemoryKinds`.
    pub PJRT_Executable_OutputMemoryKinds: PjrtUntypedFn,
    /// `PJRT_Executable_OptimizedProgram`.
    pub PJRT_Executable_OptimizedProgram: PjrtUntypedFn,
    /// `PJRT_Executable_Serialize`.
    pub PJRT_Executable_Serialize: PjrtUntypedFn,

    // ── LoadedExecutable ───────────────────────────────────────────────────
    /// `PJRT_LoadedExecutable_Destroy`.
    pub PJRT_LoadedExecutable_Destroy:
        Option<unsafe extern "C" fn(*mut PjrtLoadedExecutableDestroyArgs) -> *mut PjrtError>,
    /// `PJRT_LoadedExecutable_GetExecutable`.
    pub PJRT_LoadedExecutable_GetExecutable: PjrtUntypedFn,
    /// `PJRT_LoadedExecutable_AddressableDevices`.
    pub PJRT_LoadedExecutable_AddressableDevices: PjrtUntypedFn,
    /// `PJRT_LoadedExecutable_Delete`.
    pub PJRT_LoadedExecutable_Delete: PjrtUntypedFn,
    /// `PJRT_LoadedExecutable_IsDeleted`.
    pub PJRT_LoadedExecutable_IsDeleted: PjrtUntypedFn,
    /// `PJRT_LoadedExecutable_Execute`.
    pub PJRT_LoadedExecutable_Execute:
        Option<unsafe extern "C" fn(*mut PjrtLoadedExecutableExecuteArgs) -> *mut PjrtError>,
    /// `PJRT_Executable_DeserializeAndLoad`.
    pub PJRT_Executable_DeserializeAndLoad: PjrtUntypedFn,
    /// `PJRT_LoadedExecutable_Fingerprint`.
    pub PJRT_LoadedExecutable_Fingerprint: PjrtUntypedFn,

    // ── Buffer ─────────────────────────────────────────────────────────────
    /// `PJRT_Buffer_Destroy`.
    pub PJRT_Buffer_Destroy:
        Option<unsafe extern "C" fn(*mut PjrtBufferDestroyArgs) -> *mut PjrtError>,
    /// `PJRT_Buffer_ElementType`.
    pub PJRT_Buffer_ElementType: PjrtUntypedFn,
    /// `PJRT_Buffer_Dimensions`.
    pub PJRT_Buffer_Dimensions: PjrtUntypedFn,
    /// `PJRT_Buffer_UnpaddedDimensions`.
    pub PJRT_Buffer_UnpaddedDimensions: PjrtUntypedFn,
    /// `PJRT_Buffer_DynamicDimensionIndices`.
    pub PJRT_Buffer_DynamicDimensionIndices: PjrtUntypedFn,
    /// `PJRT_Buffer_GetMemoryLayout`.
    pub PJRT_Buffer_GetMemoryLayout: PjrtUntypedFn,
    /// `PJRT_Buffer_OnDeviceSizeInBytes`.
    pub PJRT_Buffer_OnDeviceSizeInBytes: PjrtUntypedFn,
    /// `PJRT_Buffer_Device`.
    pub PJRT_Buffer_Device: PjrtUntypedFn,
    /// `PJRT_Buffer_Memory`.
    pub PJRT_Buffer_Memory: PjrtUntypedFn,
    /// `PJRT_Buffer_Delete`.
    pub PJRT_Buffer_Delete: PjrtUntypedFn,
    /// `PJRT_Buffer_IsDeleted`.
    pub PJRT_Buffer_IsDeleted: PjrtUntypedFn,
    /// `PJRT_Buffer_CopyToDevice`.
    pub PJRT_Buffer_CopyToDevice: PjrtUntypedFn,
    /// `PJRT_Buffer_ToHostBuffer`.
    pub PJRT_Buffer_ToHostBuffer:
        Option<unsafe extern "C" fn(*mut PjrtBufferToHostBufferArgs) -> *mut PjrtError>,
}

// ── Safe error + helpers ───────────────────────────────────────────────────

/// Errors from the safe PJRT runtime layer.
#[derive(Debug, Clone)]
pub enum Error {
    /// No PJRT plugin is loaded, or the plugin omits a required entry point.
    NotAvailable(&'static str),
    /// A PJRT C-API call returned a non-null `PJRT_Error*`.
    Pjrt {
        /// Name of the PJRT call that failed.
        op: &'static str,
        /// Numeric `PJRT_Error_Code` value.
        code: u32,
        /// Human-readable error message from `PJRT_Error_Message`.
        message: String,
    },
    /// Caller precondition failure before invoking PJRT.
    Precondition {
        /// Operation name.
        op: &'static str,
        /// Reason.
        msg: String,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAvailable(op) => write!(f, "PJRT not available: {op}"),
            Self::Pjrt { op, code, message } => {
                write!(f, "{op}: PJRT error {code}: {message}")
            }
            Self::Precondition { op, msg } => write!(f, "{op}: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

/// Result alias for PJRT operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Supported program wire formats accepted by [`Client::compile`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProgramFormat {
    /// StableHLO / MLIR textual or bytecode module (`"mlir"`).
    Mlir,
    /// Serialised `HloModuleProto` (`"hlo"`).
    Hlo,
    /// Serialised `HloModuleProtoWithConfig` (`"hlo_with_config"`).
    HloWithConfig,
}

impl ProgramFormat {
    /// Wire tag passed in `PJRT_Program::format`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mlir => "mlir",
            Self::Hlo => "hlo",
            Self::HloWithConfig => "hlo_with_config",
        }
    }
}

macro_rules! api_slot {
    ($api:expr, $field:ident) => {{
        let api_ptr: *const PjrtApi = $api;
        #[allow(unused_unsafe)]
        let struct_size = unsafe { core::ptr::addr_of!((*api_ptr).struct_size).read() };
        let end = offset_of!(PjrtApi, $field) + size_of::<usize>();
        if struct_size < end {
            return Err(Error::NotAvailable(stringify!($field)));
        }
        #[allow(unused_unsafe)]
        match unsafe { core::ptr::addr_of!((*api_ptr).$field).read() } {
            Some(f) => f,
            None => return Err(Error::NotAvailable(stringify!($field))),
        }
    }};
}

unsafe fn check_pjrt(api: *const PjrtApi, op: &'static str, err: *mut PjrtError) -> Result<()> {
    if err.is_null() {
        return Ok(());
    }
    let struct_size = core::ptr::addr_of!((*api).struct_size).read();

    let mut code = PjrtErrorCode::Unknown as u32;
    if struct_size >= offset_of!(PjrtApi, PJRT_Error_GetCode) + size_of::<usize>() {
        if let Some(get_code) = core::ptr::addr_of!((*api).PJRT_Error_GetCode).read() {
            let mut args = PjrtErrorGetCodeArgs {
                struct_size: size_of::<PjrtErrorGetCodeArgs>(),
                extension_start: core::ptr::null_mut(),
                error: err,
                code: 0,
            };
            let _ = get_code(&mut args);
            code = args.code;
        }
    }

    let mut message = String::new();
    if struct_size >= offset_of!(PjrtApi, PJRT_Error_Message) + size_of::<usize>() {
        if let Some(get_msg) = core::ptr::addr_of!((*api).PJRT_Error_Message).read() {
            let mut args = PjrtErrorMessageArgs {
                struct_size: size_of::<PjrtErrorMessageArgs>(),
                extension_start: core::ptr::null_mut(),
                error: err,
                message: core::ptr::null(),
                message_size: 0,
            };
            get_msg(&mut args);
            if !args.message.is_null() && args.message_size > 0 {
                let bytes =
                    core::slice::from_raw_parts(args.message.cast::<u8>(), args.message_size);
                message = String::from_utf8_lossy(bytes).into_owned();
            }
        }
    }

    if struct_size >= offset_of!(PjrtApi, PJRT_Error_Destroy) + size_of::<usize>() {
        if let Some(destroy) = core::ptr::addr_of!((*api).PJRT_Error_Destroy).read() {
            let mut args = PjrtErrorDestroyArgs {
                struct_size: size_of::<PjrtErrorDestroyArgs>(),
                extension_start: core::ptr::null_mut(),
                error: err,
            };
            destroy(&mut args);
        }
    }

    Err(Error::Pjrt { op, code, message })
}

unsafe fn await_and_destroy_event(api: *const PjrtApi, event: *mut PjrtEvent) -> Result<()> {
    if event.is_null() {
        return Ok(());
    }
    let await_fn = api_slot!(api, PJRT_Event_Await);
    let mut await_args = PjrtEventAwaitArgs {
        struct_size: size_of::<PjrtEventAwaitArgs>(),
        extension_start: core::ptr::null_mut(),
        event,
    };
    let res = check_pjrt(api, "PJRT_Event_Await", await_fn(&mut await_args));
    if let Ok(destroy_fn) = (|| -> Result<_> { Ok(api_slot!(api, PJRT_Event_Destroy)) })() {
        let mut destroy_args = PjrtEventDestroyArgs {
            struct_size: size_of::<PjrtEventDestroyArgs>(),
            extension_start: core::ptr::null_mut(),
            event,
        };
        let err = destroy_fn(&mut destroy_args);
        let _ = check_pjrt(api, "PJRT_Event_Destroy", err);
    }
    res
}

// ── Safe Client / Device / Buffer / LoadedExecutable ───────────────────────

/// Device metadata returned by [`Client::devices`] / [`Client::addressable_devices`].
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// Raw `PJRT_Device*` owned by the parent [`Client`].
    pub raw: *mut PjrtDevice,
    /// Global device ID from `PJRT_DeviceDescription_Id`.
    pub id: i32,
    /// Device kind string from `PJRT_DeviceDescription_Kind` (e.g. `"TPU v5 lite"`).
    pub kind: String,
}

unsafe impl Send for DeviceInfo {}
unsafe impl Sync for DeviceInfo {}

/// Owned `PJRT_Client` handle created from the loaded PJRT plugin.
pub struct Client {
    api: *const PjrtApi,
    raw: *mut PjrtClient,
}

unsafe impl Send for Client {}
unsafe impl Sync for Client {}

impl Client {
    /// Initialise the loaded PJRT plugin (if it exports `PJRT_Plugin_Initialize`)
    /// and create a `PJRT_Client` via `PJRT_Client_Create`.
    pub fn new() -> Result<Arc<Self>> {
        let api = crate::drv::pjrt_api_ptr().ok_or(Error::NotAvailable("GetPjrtApi"))?;
        // SAFETY: `drv::pjrt_api_ptr` returns the process-lifetime `PJRT_Api`
        // table owned by the lazily-loaded plugin library.
        unsafe { Self::from_api(api) }
    }

    /// Create a client from an explicit `PJRT_Api` table pointer.
    ///
    /// # Safety
    /// `api` must point to a valid `PJRT_Api` table that lives for the duration
    /// of the returned `Client`.
    pub unsafe fn from_api(api: *const PjrtApi) -> Result<Arc<Self>> {
        if api.is_null() {
            return Err(Error::NotAvailable("PJRT_Api is null"));
        }
        unsafe {
            let struct_size = core::ptr::addr_of!((*api).struct_size).read();
            if struct_size >= offset_of!(PjrtApi, PJRT_Plugin_Initialize) + size_of::<usize>() {
                if let Some(init_fn) = core::ptr::addr_of!((*api).PJRT_Plugin_Initialize).read() {
                    let mut args = PjrtPluginInitializeArgs {
                        struct_size: size_of::<PjrtPluginInitializeArgs>(),
                        extension_start: core::ptr::null_mut(),
                    };
                    check_pjrt(api, "PJRT_Plugin_Initialize", init_fn(&mut args))?;
                }
            }

            let create_fn = api_slot!(api, PJRT_Client_Create);
            let mut args = PjrtClientCreateArgs {
                struct_size: size_of::<PjrtClientCreateArgs>(),
                extension_start: core::ptr::null_mut(),
                create_options: core::ptr::null(),
                num_options: 0,
                kv_get_callback: core::ptr::null(),
                kv_get_user_arg: core::ptr::null_mut(),
                kv_put_callback: core::ptr::null(),
                kv_put_user_arg: core::ptr::null_mut(),
                client: core::ptr::null_mut(),
                kv_try_get_callback: core::ptr::null(),
                kv_try_get_user_arg: core::ptr::null_mut(),
            };
            check_pjrt(api, "PJRT_Client_Create", create_fn(&mut args))?;
            Ok(Arc::new(Self {
                api,
                raw: args.client,
            }))
        }
    }

    /// Raw `PJRT_Client*` handle.
    #[inline]
    pub fn raw(&self) -> *mut PjrtClient {
        self.raw
    }

    /// Platform name reported by `PJRT_Client_PlatformName` (e.g. `"tpu"`).
    pub fn platform_name(&self) -> Result<String> {
        let f = api_slot!(self.api, PJRT_Client_PlatformName);
        let mut args = PjrtClientPlatformNameArgs {
            struct_size: size_of::<PjrtClientPlatformNameArgs>(),
            extension_start: core::ptr::null_mut(),
            client: self.raw,
            platform_name: core::ptr::null(),
            platform_name_size: 0,
        };
        unsafe {
            check_pjrt(self.api, "PJRT_Client_PlatformName", f(&mut args))?;
            if args.platform_name.is_null() || args.platform_name_size == 0 {
                return Ok(String::new());
            }
            let bytes = core::slice::from_raw_parts(
                args.platform_name.cast::<u8>(),
                args.platform_name_size,
            );
            Ok(String::from_utf8_lossy(bytes).into_owned())
        }
    }

    /// Enumerate all devices visible to the runtime via `PJRT_Client_Devices`.
    pub fn devices(&self) -> Result<Vec<DeviceInfo>> {
        let f = api_slot!(self.api, PJRT_Client_Devices);
        let mut args = PjrtClientDevicesArgs {
            struct_size: size_of::<PjrtClientDevicesArgs>(),
            extension_start: core::ptr::null_mut(),
            client: self.raw,
            devices: core::ptr::null(),
            num_devices: 0,
        };
        unsafe {
            check_pjrt(self.api, "PJRT_Client_Devices", f(&mut args))?;
            self.describe_devices(args.devices, args.num_devices)
        }
    }

    /// Enumerate host-addressable devices via `PJRT_Client_AddressableDevices`.
    pub fn addressable_devices(&self) -> Result<Vec<DeviceInfo>> {
        let f = api_slot!(self.api, PJRT_Client_AddressableDevices);
        let mut args = PjrtClientAddressableDevicesArgs {
            struct_size: size_of::<PjrtClientAddressableDevicesArgs>(),
            extension_start: core::ptr::null_mut(),
            client: self.raw,
            addressable_devices: core::ptr::null(),
            num_addressable_devices: 0,
        };
        unsafe {
            check_pjrt(self.api, "PJRT_Client_AddressableDevices", f(&mut args))?;
            self.describe_devices(args.addressable_devices, args.num_addressable_devices)
        }
    }

    unsafe fn describe_devices(
        &self,
        ptr: *const *mut PjrtDevice,
        count: usize,
    ) -> Result<Vec<DeviceInfo>> {
        if ptr.is_null() || count == 0 {
            return Ok(Vec::new());
        }
        let get_desc = api_slot!(self.api, PJRT_Device_GetDescription);
        let get_id = api_slot!(self.api, PJRT_DeviceDescription_Id);
        let get_kind = api_slot!(self.api, PJRT_DeviceDescription_Kind);

        let slice = core::slice::from_raw_parts(ptr, count);
        let mut out = Vec::with_capacity(count);
        for &dev in slice {
            let mut dargs = PjrtDeviceGetDescriptionArgs {
                struct_size: size_of::<PjrtDeviceGetDescriptionArgs>(),
                extension_start: core::ptr::null_mut(),
                device: dev,
                device_description: core::ptr::null_mut(),
            };
            check_pjrt(self.api, "PJRT_Device_GetDescription", get_desc(&mut dargs))?;

            let mut id_args = PjrtDeviceDescriptionIdArgs {
                struct_size: size_of::<PjrtDeviceDescriptionIdArgs>(),
                extension_start: core::ptr::null_mut(),
                device_description: dargs.device_description,
                id: 0,
            };
            check_pjrt(self.api, "PJRT_DeviceDescription_Id", get_id(&mut id_args))?;

            let mut kind_args = PjrtDeviceDescriptionKindArgs {
                struct_size: size_of::<PjrtDeviceDescriptionKindArgs>(),
                extension_start: core::ptr::null_mut(),
                device_description: dargs.device_description,
                device_kind: core::ptr::null(),
                device_kind_size: 0,
            };
            check_pjrt(
                self.api,
                "PJRT_DeviceDescription_Kind",
                get_kind(&mut kind_args),
            )?;
            let kind = if kind_args.device_kind.is_null() || kind_args.device_kind_size == 0 {
                String::new()
            } else {
                let bytes = core::slice::from_raw_parts(
                    kind_args.device_kind.cast::<u8>(),
                    kind_args.device_kind_size,
                );
                String::from_utf8_lossy(bytes).into_owned()
            };
            out.push(DeviceInfo {
                raw: dev,
                id: id_args.id,
                kind,
            });
        }
        Ok(out)
    }

    /// Compile a serialised StableHLO/MLIR or HLO module via `PJRT_Client_Compile`.
    pub fn compile(
        self: &Arc<Self>,
        code: &[u8],
        format: ProgramFormat,
    ) -> Result<LoadedExecutable> {
        let f = api_slot!(self.api, PJRT_Client_Compile);
        let fmt = format.as_str();
        let prog = PjrtProgram {
            struct_size: size_of::<PjrtProgram>(),
            extension_start: core::ptr::null_mut(),
            code: code.as_ptr() as *mut c_char,
            code_size: code.len(),
            format: fmt.as_ptr() as *const c_char,
            format_size: fmt.len(),
        };
        let mut args = PjrtClientCompileArgs {
            struct_size: size_of::<PjrtClientCompileArgs>(),
            extension_start: core::ptr::null_mut(),
            client: self.raw,
            program: &prog,
            compile_options: core::ptr::null(),
            compile_options_size: 0,
            executable: core::ptr::null_mut(),
        };
        unsafe {
            check_pjrt(self.api, "PJRT_Client_Compile", f(&mut args))?;
        }
        Ok(LoadedExecutable {
            client: self.clone(),
            raw: args.executable,
        })
    }

    /// Upload a dense host byte buffer to `device` via
    /// `PJRT_Client_BufferFromHostBuffer` and await transfer completion.
    pub fn buffer_from_host(
        self: &Arc<Self>,
        data: &[u8],
        dtype: PjrtBufferType,
        dims: &[i64],
        device: &DeviceInfo,
    ) -> Result<Buffer> {
        let f = api_slot!(self.api, PJRT_Client_BufferFromHostBuffer);
        let mut args = PjrtClientBufferFromHostBufferArgs {
            struct_size: size_of::<PjrtClientBufferFromHostBufferArgs>(),
            extension_start: core::ptr::null_mut(),
            client: self.raw,
            data: data.as_ptr() as *const c_void,
            type_: dtype,
            dims: dims.as_ptr(),
            num_dims: dims.len(),
            byte_strides: core::ptr::null(),
            num_byte_strides: 0,
            host_buffer_semantics: PjrtHostBufferSemantics::ImmutableUntilTransferCompletes,
            device: device.raw,
            memory: core::ptr::null_mut(),
            device_layout: core::ptr::null_mut(),
            done_with_host_buffer: core::ptr::null_mut(),
            buffer: core::ptr::null_mut(),
        };
        unsafe {
            check_pjrt(self.api, "PJRT_Client_BufferFromHostBuffer", f(&mut args))?;
            await_and_destroy_event(self.api, args.done_with_host_buffer)?;
        }
        Ok(Buffer {
            client: self.clone(),
            raw: args.buffer,
        })
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        unsafe {
            let struct_size = core::ptr::addr_of!((*self.api).struct_size).read();
            if struct_size >= offset_of!(PjrtApi, PJRT_Client_Destroy) + size_of::<usize>() {
                if let Some(destroy) = core::ptr::addr_of!((*self.api).PJRT_Client_Destroy).read() {
                    let mut args = PjrtClientDestroyArgs {
                        struct_size: size_of::<PjrtClientDestroyArgs>(),
                        extension_start: core::ptr::null_mut(),
                        client: self.raw,
                    };
                    let err = destroy(&mut args);
                    let _ = check_pjrt(self.api, "PJRT_Client_Destroy", err);
                }
            }
        }
    }
}

/// Owned `PJRT_Buffer` allocated on a PJRT device.
pub struct Buffer {
    client: Arc<Client>,
    raw: *mut PjrtBuffer,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// Raw `PJRT_Buffer*` handle.
    #[inline]
    pub fn raw(&self) -> *mut PjrtBuffer {
        self.raw
    }

    /// Copy the device buffer back into a host `Vec<u8>` via
    /// `PJRT_Buffer_ToHostBuffer` and await the completion event.
    pub fn to_host_bytes(&self) -> Result<Vec<u8>> {
        let f = api_slot!(self.client.api, PJRT_Buffer_ToHostBuffer);
        // First call with `dst = null` queries the required byte size.
        let mut query = PjrtBufferToHostBufferArgs {
            struct_size: size_of::<PjrtBufferToHostBufferArgs>(),
            extension_start: core::ptr::null_mut(),
            src: self.raw,
            host_layout: core::ptr::null_mut(),
            dst: core::ptr::null_mut(),
            dst_size: 0,
            event: core::ptr::null_mut(),
        };
        unsafe {
            check_pjrt(
                self.client.api,
                "PJRT_Buffer_ToHostBuffer(size)",
                f(&mut query),
            )?;
        }
        let mut out = vec![0u8; query.dst_size];
        let mut copy = PjrtBufferToHostBufferArgs {
            struct_size: size_of::<PjrtBufferToHostBufferArgs>(),
            extension_start: core::ptr::null_mut(),
            src: self.raw,
            host_layout: core::ptr::null_mut(),
            dst: out.as_mut_ptr() as *mut c_void,
            dst_size: out.len(),
            event: core::ptr::null_mut(),
        };
        unsafe {
            check_pjrt(self.client.api, "PJRT_Buffer_ToHostBuffer", f(&mut copy))?;
            await_and_destroy_event(self.client.api, copy.event)?;
        }
        Ok(out)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        unsafe {
            let struct_size = core::ptr::addr_of!((*self.client.api).struct_size).read();
            if struct_size >= offset_of!(PjrtApi, PJRT_Buffer_Destroy) + size_of::<usize>() {
                if let Some(destroy) =
                    core::ptr::addr_of!((*self.client.api).PJRT_Buffer_Destroy).read()
                {
                    let mut args = PjrtBufferDestroyArgs {
                        struct_size: size_of::<PjrtBufferDestroyArgs>(),
                        extension_start: core::ptr::null_mut(),
                        buffer: self.raw,
                    };
                    let err = destroy(&mut args);
                    let _ = check_pjrt(self.client.api, "PJRT_Buffer_Destroy", err);
                }
            }
        }
    }
}

/// Owned `PJRT_LoadedExecutable` produced by [`Client::compile`].
pub struct LoadedExecutable {
    client: Arc<Client>,
    raw: *mut PjrtLoadedExecutable,
}

unsafe impl Send for LoadedExecutable {}
unsafe impl Sync for LoadedExecutable {}

impl LoadedExecutable {
    /// Raw `PJRT_LoadedExecutable*` handle.
    #[inline]
    pub fn raw(&self) -> *mut PjrtLoadedExecutable {
        self.raw
    }

    /// Execute this compiled program on a single device (or its compiled device
    /// assignment when `device` is `None`) with `inputs`, awaiting completion
    /// and returning `num_outputs` output [`Buffer`]s.
    pub fn execute(
        &self,
        inputs: &[&Buffer],
        num_outputs: usize,
        device: Option<&DeviceInfo>,
    ) -> Result<Vec<Buffer>> {
        let f = api_slot!(self.client.api, PJRT_LoadedExecutable_Execute);
        let mut opts = PjrtExecuteOptions {
            struct_size: size_of::<PjrtExecuteOptions>(),
            extension_start: core::ptr::null_mut(),
            send_callbacks: core::ptr::null_mut(),
            recv_callbacks: core::ptr::null_mut(),
            num_send_ops: 0,
            num_recv_ops: 0,
            launch_id: 0,
        };
        let in_ptrs: Vec<*mut PjrtBuffer> = inputs.iter().map(|b| b.raw).collect();
        let in_lists: [*const *mut PjrtBuffer; 1] = [in_ptrs.as_ptr()];
        let mut out_ptrs: Vec<*mut PjrtBuffer> = vec![core::ptr::null_mut(); num_outputs];
        let out_lists: [*mut *mut PjrtBuffer; 1] = [out_ptrs.as_mut_ptr()];
        let mut events: [*mut PjrtEvent; 1] = [core::ptr::null_mut()];

        let mut args = PjrtLoadedExecutableExecuteArgs {
            struct_size: size_of::<PjrtLoadedExecutableExecuteArgs>(),
            extension_start: core::ptr::null_mut(),
            executable: self.raw,
            options: &mut opts,
            argument_lists: in_lists.as_ptr(),
            num_devices: 1,
            num_args: inputs.len(),
            output_lists: out_lists.as_ptr(),
            device_complete_events: events.as_mut_ptr(),
            execute_device: device.map(|d| d.raw).unwrap_or(core::ptr::null_mut()),
        };
        unsafe {
            check_pjrt(
                self.client.api,
                "PJRT_LoadedExecutable_Execute",
                f(&mut args),
            )?;
            await_and_destroy_event(self.client.api, events[0])?;
        }
        Ok(out_ptrs
            .into_iter()
            .map(|raw| Buffer {
                client: self.client.clone(),
                raw,
            })
            .collect())
    }
}

impl Drop for LoadedExecutable {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        unsafe {
            let struct_size = core::ptr::addr_of!((*self.client.api).struct_size).read();
            if struct_size
                >= offset_of!(PjrtApi, PJRT_LoadedExecutable_Destroy) + size_of::<usize>()
            {
                if let Some(destroy) =
                    core::ptr::addr_of!((*self.client.api).PJRT_LoadedExecutable_Destroy).read()
                {
                    let mut args = PjrtLoadedExecutableDestroyArgs {
                        struct_size: size_of::<PjrtLoadedExecutableDestroyArgs>(),
                        extension_start: core::ptr::null_mut(),
                        executable: self.raw,
                    };
                    let err = destroy(&mut args);
                    let _ = check_pjrt(self.client.api, "PJRT_LoadedExecutable_Destroy", err);
                }
            }
        }
    }
}

// ── StableHLO builder helper ───────────────────────────────────────────────

/// Emit a minimal textual StableHLO MLIR module that adds `1.0` to every
/// element of a 1-D `tensor<{len}xf32>`. Pass its bytes with
/// [`ProgramFormat::Mlir`] to [`Client::compile`].
pub fn stablehlo_add_one_f32(len: usize) -> String {
    format!(
        "module @add_one {{\n\
         \x20\x20func.func @main(%arg0: tensor<{len}xf32>) -> tensor<{len}xf32> {{\n\
         \x20\x20\x20\x20%0 = stablehlo.constant dense<1.0> : tensor<{len}xf32>\n\
         \x20\x20\x20\x20%1 = stablehlo.add %arg0, %0 : tensor<{len}xf32>\n\
         \x20\x20\x20\x20return %1 : tensor<{len}xf32>\n\
         \x20\x20}}\n\
         }}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stablehlo_add_one_emits_valid_module_text() {
        let mlir = stablehlo_add_one_f32(16);
        assert!(mlir.contains("func.func @main(%arg0: tensor<16xf32>) -> tensor<16xf32>"));
        assert!(mlir.contains("stablehlo.constant dense<1.0> : tensor<16xf32>"));
        assert!(mlir.contains("stablehlo.add %arg0, %0 : tensor<16xf32>"));
    }

    #[test]
    fn program_format_tags_match_pjrt_spec() {
        assert_eq!(ProgramFormat::Mlir.as_str(), "mlir");
        assert_eq!(ProgramFormat::Hlo.as_str(), "hlo");
        assert_eq!(ProgramFormat::HloWithConfig.as_str(), "hlo_with_config");
    }
}
