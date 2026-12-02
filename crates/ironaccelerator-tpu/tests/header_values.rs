//! Pins the hand-written PJRT C-API values, struct layouts, and `PJRT_Api`
//! slot order against OpenXLA's `xla/pjrt/c/pjrt_c_api.h`.

use core::mem::{offset_of, size_of};
use ironaccelerator_tpu::pjrt::*;

#[test]
fn pjrt_enums_match_header() {
    assert_eq!(PjrtErrorCode::Ok as u32, 0);
    assert_eq!(PjrtErrorCode::InvalidArgument as u32, 3);
    assert_eq!(PjrtErrorCode::NotFound as u32, 5);
    assert_eq!(PjrtErrorCode::Unimplemented as u32, 12);
    assert_eq!(PjrtErrorCode::Unavailable as u32, 14);
    assert_eq!(PjrtErrorCode::Unauthenticated as u32, 16);

    assert_eq!(PjrtBufferType::Invalid as u32, 0);
    assert_eq!(PjrtBufferType::Pred as u32, 1);
    assert_eq!(PjrtBufferType::S8 as u32, 2);
    assert_eq!(PjrtBufferType::S32 as u32, 4);
    assert_eq!(PjrtBufferType::U8 as u32, 6);
    assert_eq!(PjrtBufferType::F16 as u32, 10);
    assert_eq!(PjrtBufferType::F32 as u32, 11);
    assert_eq!(PjrtBufferType::F64 as u32, 12);
    assert_eq!(PjrtBufferType::Bf16 as u32, 13);
    assert_eq!(PjrtBufferType::F8E5M2 as u32, 16);
    assert_eq!(PjrtBufferType::F8E4M3Fn as u32, 17);

    assert_eq!(PjrtHostBufferSemantics::ImmutableOnlyDuringCall as u32, 0);
    assert_eq!(
        PjrtHostBufferSemantics::ImmutableUntilTransferCompletes as u32,
        1
    );
    assert_eq!(PjrtHostBufferSemantics::ImmutableZeroCopy as u32, 2);
    assert_eq!(PjrtHostBufferSemantics::MutableZeroCopy as u32, 3);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn pjrt_args_struct_layouts_x64() {
    assert_eq!(size_of::<PjrtApiVersion>(), 24);
    assert_eq!(offset_of!(PjrtApiVersion, major_version), 16);
    assert_eq!(offset_of!(PjrtApiVersion, minor_version), 20);

    assert_eq!(size_of::<PjrtClientCreateArgs>(), 88);
    assert_eq!(offset_of!(PjrtClientCreateArgs, create_options), 16);
    assert_eq!(offset_of!(PjrtClientCreateArgs, client), 64);
    assert_eq!(offset_of!(PjrtClientCreateArgs, kv_try_get_user_arg), 80);

    assert_eq!(size_of::<PjrtClientDevicesArgs>(), 40);
    assert_eq!(offset_of!(PjrtClientDevicesArgs, devices), 24);
    assert_eq!(offset_of!(PjrtClientDevicesArgs, num_devices), 32);

    assert_eq!(size_of::<PjrtProgram>(), 48);
    assert_eq!(offset_of!(PjrtProgram, code), 16);
    assert_eq!(offset_of!(PjrtProgram, format), 32);

    assert_eq!(size_of::<PjrtClientCompileArgs>(), 56);
    assert_eq!(offset_of!(PjrtClientCompileArgs, program), 24);
    assert_eq!(offset_of!(PjrtClientCompileArgs, executable), 48);

    assert_eq!(size_of::<PjrtLoadedExecutableExecuteArgs>(), 80);
    assert_eq!(offset_of!(PjrtLoadedExecutableExecuteArgs, options), 24);
    assert_eq!(
        offset_of!(PjrtLoadedExecutableExecuteArgs, argument_lists),
        32
    );
    assert_eq!(
        offset_of!(PjrtLoadedExecutableExecuteArgs, output_lists),
        56
    );
    assert_eq!(
        offset_of!(PjrtLoadedExecutableExecuteArgs, execute_device),
        72
    );

    assert_eq!(size_of::<PjrtBufferToHostBufferArgs>(), 56);
    assert_eq!(offset_of!(PjrtBufferToHostBufferArgs, dst), 32);
    assert_eq!(offset_of!(PjrtBufferToHostBufferArgs, event), 48);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn pjrt_api_table_offsets_x64() {
    // Header prefix: struct_size (8) + extension_start (8) + PjrtApiVersion (24) = 40 bytes.
    const BASE: usize = 40;
    const P: usize = size_of::<usize>();
    macro_rules! slot {
        ($field:ident, $idx:expr) => {
            assert_eq!(
                offset_of!(PjrtApi, $field),
                BASE + $idx * P,
                stringify!($field)
            );
        };
    }
    slot!(PJRT_Error_Destroy, 0);
    slot!(PJRT_Error_Message, 1);
    slot!(PJRT_Error_GetCode, 2);
    slot!(PJRT_Plugin_Initialize, 3);
    slot!(PJRT_Plugin_Attributes, 4);
    slot!(PJRT_Event_Destroy, 5);
    slot!(PJRT_Event_Await, 8);
    slot!(PJRT_Client_Create, 10);
    slot!(PJRT_Client_Destroy, 11);
    slot!(PJRT_Client_PlatformName, 12);
    slot!(PJRT_Client_Devices, 15);
    slot!(PJRT_Client_AddressableDevices, 16);
    slot!(PJRT_Client_Compile, 20);
    slot!(PJRT_Client_BufferFromHostBuffer, 22);
    slot!(PJRT_DeviceDescription_Id, 23);
    slot!(PJRT_DeviceDescription_Kind, 26);
    slot!(PJRT_Device_GetDescription, 29);
    slot!(PJRT_LoadedExecutable_Destroy, 50);
    slot!(PJRT_LoadedExecutable_Execute, 55);
    slot!(PJRT_Buffer_Destroy, 58);
    slot!(PJRT_Buffer_ToHostBuffer, 70);
}
