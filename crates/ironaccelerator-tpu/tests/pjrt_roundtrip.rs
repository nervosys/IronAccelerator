//! PJRT add-one round-trip test.
//!
//! Runs when a PJRT plugin is available (`IRON_PJRT_PLUGIN` or `libtpu.so` /
//! `pjrt_c_api_tpu_plugin.so`); skips cleanly on hosts without one.

use ironaccelerator_tpu::drv;
use ironaccelerator_tpu::pjrt::{stablehlo_add_one_f32, Client, PjrtBufferType, ProgramFormat};

#[test]
fn pjrt_add_one_roundtrip() {
    if !drv::is_plugin_available() {
        eprintln!("SKIPPED pjrt_add_one_roundtrip: no PJRT plugin on this host");
        return;
    }

    let client = Client::new().expect("PJRT_Client_Create");
    let platform = client.platform_name().expect("PJRT_Client_PlatformName");
    let devices = client
        .addressable_devices()
        .expect("PJRT_Client_AddressableDevices");
    assert!(
        !devices.is_empty(),
        "PJRT platform `{platform}` reported zero addressable devices"
    );

    const N: usize = 8;
    let mlir = stablehlo_add_one_f32(N);
    let exec = client
        .compile(mlir.as_bytes(), ProgramFormat::Mlir)
        .expect("PJRT_Client_Compile");

    let input: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let input_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let in_buf = client
        .buffer_from_host(&input_bytes, PjrtBufferType::F32, &[N as i64], &devices[0])
        .expect("buffer_from_host");

    let outputs = exec
        .execute(&[&in_buf], 1, Some(&devices[0]))
        .expect("PJRT_LoadedExecutable_Execute");
    assert_eq!(outputs.len(), 1);
    let out_bytes = outputs[0].to_host_bytes().expect("to_host_bytes");
    let got: Vec<f32> = out_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for (i, (g, want)) in got.iter().zip(input.iter().map(|v| v + 1.0)).enumerate() {
        assert!((g - want).abs() < 1e-6, "element {i}: got {g}, want {want}");
    }
    eprintln!(
        "pjrt_add_one_roundtrip: verified {N} f32 on {platform} ({})",
        devices[0].kind
    );
}
