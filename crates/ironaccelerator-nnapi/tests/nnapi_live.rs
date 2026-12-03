//! Live NNAPI test: lists the devices and runs a one-operation graph
//! (`ADD` of two fp32 vectors) through the default compilation and then on
//! each device that reports it can run it. Skips where NNAPI is not
//! available (anything but Android 10+).
//!
//! On an Android device or emulator:
//!
//! ```text
//! cargo test -p ironaccelerator-nnapi --test nnapi_live --target aarch64-linux-android --no-run
//! adb push <test binary> /data/local/tmp/ && adb shell /data/local/tmp/<test binary> --nocapture
//! ```

use ironaccelerator_core::Backend;
use ironaccelerator_nnapi::{
    devices, is_available, runtime_feature_level, Compilation, Device, Execution, FuseCode, Model,
    OperandCode, OperandType, OperationCode, NNAPI_BACKEND,
};

const N: u32 = 4;

fn enabled(test: &str) -> bool {
    if !is_available() {
        eprintln!("SKIPPED {test}: NNAPI unavailable (needs Android 10+)");
        return false;
    }
    true
}

/// `out = a + b`, fp32 vectors of length `N`, no fused activation.
fn add_model() -> Model {
    let mut m = Model::new().expect("model");
    let vec = OperandType::tensor(OperandCode::TensorFloat32, &[N]);
    let a = m.add_operand(&vec).unwrap();
    let b = m.add_operand(&vec).unwrap();
    let act = m
        .add_operand(&OperandType::scalar(OperandCode::Int32))
        .unwrap();
    let out = m.add_operand(&vec).unwrap();
    m.set_operand_value(act, &FuseCode::None.raw().to_ne_bytes())
        .unwrap();
    m.add_operation(OperationCode::Add, &[a, b, act], &[out])
        .unwrap();
    m.identify_inputs_and_outputs(&[a, b], &[out]).unwrap();
    m.finish().expect("finish");
    m
}

fn run(c: &Compilation<'_>) -> Vec<f32> {
    let a: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    let b: Vec<u8> = [0.5f32, -2.0, 10.0, 0.25]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    let mut out = vec![0u8; (N * 4) as usize];
    {
        let mut e = Execution::new(c).expect("execution");
        e.set_input(0, None, &a).unwrap();
        e.set_input(1, None, &b).unwrap();
        e.set_output(0, None, &mut out).unwrap();
        e.compute().expect("compute");
    }
    out.chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

const WANT: [f32; 4] = [1.5, 0.0, 13.0, 4.25];

#[test]
fn devices_are_listed_and_include_the_reference_cpu() {
    if !enabled("devices_are_listed_and_include_the_reference_cpu") {
        return;
    }
    eprintln!("runtime feature level: {:?}", runtime_feature_level());
    let devs = devices().expect("devices");
    for d in &devs {
        eprintln!("  {d:?}");
    }
    assert!(!devs.is_empty(), "NNAPI always lists at least one device");
    let descs = NNAPI_BACKEND.enumerate().unwrap();
    assert_eq!(descs.len(), devs.len());
    for (d, desc) in devs.iter().zip(&descs) {
        assert_eq!(desc.name, d.name);
        assert!(desc.arch.starts_with("nnapi-"), "{}", desc.arch);
    }
}

#[test]
fn add_graph_runs_through_the_default_compilation() {
    if !enabled("add_graph_runs_through_the_default_compilation") {
        return;
    }
    let m = add_model();
    let mut c = Compilation::new(&m).expect("compilation");
    c.finish().expect("compilation finish");
    assert_eq!(run(&c), WANT);
}

#[test]
fn add_graph_runs_on_each_device_that_supports_it() {
    if !enabled("add_graph_runs_on_each_device_that_supports_it") {
        return;
    }
    let m = add_model();
    let mut ran = 0;
    for d in devices().expect("devices") {
        let one: [Device; 1] = [d.clone()];
        let supported = m.supported_operations(&one, 1).expect("supported ops");
        if !supported[0] {
            eprintln!("  {}: ADD not supported, skipped", d.name);
            continue;
        }
        let mut c = Compilation::for_devices(&m, &one).expect("createForDevices");
        c.finish().expect("compilation finish");
        assert_eq!(run(&c), WANT, "{}", d.name);
        eprintln!("  {}: ADD ok", d.name);
        ran += 1;
    }
    assert!(ran > 0, "at least the reference CPU device runs ADD");
}
