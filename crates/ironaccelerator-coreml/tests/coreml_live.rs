//! Live Core ML test. Runs on any Apple host with macOS 14+ / iOS 17+ and
//! skips elsewhere.
//!
//! `IRON_COREML_TEST_MODEL` names a `.mlmodel` / `.mlpackage` with one
//! fp32 multi-array input `x` of shape `[4]` and one output `y = x + x`.
//! CI builds it with coremltools (see `.github/workflows/ci.yml`):
//!
//! ```python
//! import coremltools as ct
//! from coremltools.converters.mil import Builder as mb
//! @mb.program(input_specs=[mb.TensorSpec(shape=(4,))])
//! def prog(x):
//!     return mb.add(x=x, y=x, name="y")
//! ct.convert(prog, convert_to="mlprogram",
//!            minimum_deployment_target=ct.target.macOS14).save("double.mlpackage")
//! ```

use std::path::PathBuf;

use ironaccelerator_core::{Backend, CapabilityFlags};
use ironaccelerator_coreml::{
    compile_model, compute_devices, is_available, ArrayDType, ComputeDeviceKind, ComputeUnits,
    FeatureKind, Model, MultiArrayRef, COREML_BACKEND,
};

fn enabled(test: &str) -> bool {
    if !is_available() {
        eprintln!("SKIPPED {test}: Core ML device API unavailable (needs macOS 14+ / iOS 17+)");
        return false;
    }
    true
}

#[test]
fn compute_devices_include_the_cpu_and_agree_with_the_backend() {
    if !enabled("compute_devices_include_the_cpu_and_agree_with_the_backend") {
        return;
    }
    let devices = compute_devices();
    eprintln!("Core ML compute devices: {devices:?}");
    assert!(
        devices.iter().any(|d| d.kind == ComputeDeviceKind::Cpu),
        "Core ML always offers the CPU"
    );
    let descs = COREML_BACKEND.enumerate().unwrap();
    assert_eq!(descs.len(), devices.len());
    for (d, desc) in devices.iter().zip(&descs) {
        let ane = desc.capability.flags.contains(CapabilityFlags::ANE);
        assert_eq!(
            ane,
            d.kind == ComputeDeviceKind::NeuralEngine,
            "{}",
            desc.name
        );
        if let Some(n) = d.neural_engine_cores {
            assert!(n > 0, "a reported Neural Engine has cores");
        }
        eprintln!("  {} [{}]", desc.name, desc.arch);
    }
}

#[test]
fn compiled_model_runs_on_every_compute_unit_set() {
    let test = "compiled_model_runs_on_every_compute_unit_set";
    if !enabled(test) {
        return;
    }
    let Some(src) = std::env::var_os("IRON_COREML_TEST_MODEL").map(PathBuf::from) else {
        eprintln!("SKIPPED {test}: IRON_COREML_TEST_MODEL unset");
        return;
    };
    let compiled = compile_model(&src).expect("compile_model");
    assert!(compiled.is_dir(), "compiled model is a .mlmodelc directory");

    let x: [f32; 4] = [1.0, -2.0, 3.5, 0.25];
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_ne_bytes()).collect();
    for units in [
        ComputeUnits::CpuOnly,
        ComputeUnits::CpuAndGpu,
        ComputeUnits::CpuAndNeuralEngine,
        ComputeUnits::All,
    ] {
        let model = Model::load(&compiled, units).expect("load");
        let inputs = model.inputs();
        assert_eq!(inputs.len(), 1, "{inputs:?}");
        assert_eq!(inputs[0].name, "x");
        assert_eq!(inputs[0].kind, FeatureKind::MultiArray);
        assert_eq!(inputs[0].array, Some((Some(ArrayDType::F32), vec![4])));
        assert_eq!(model.outputs()[0].name, "y");

        let out = model
            .predict(&[MultiArrayRef {
                name: "x",
                dtype: ArrayDType::F32,
                shape: &[4],
                data: &bytes,
            }])
            .expect("predict");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, "y");
        assert_eq!(out[0].shape, vec![4]);
        // The Neural Engine and GPU may compute in fp16: compare in f32
        // after reading whatever type came back.
        let y: Vec<f32> = match out[0].dtype {
            ArrayDType::F32 => out[0]
                .data
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
                .collect(),
            ArrayDType::F16 => out[0]
                .data
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_ne_bytes(c.try_into().unwrap())))
                .collect(),
            other => panic!("unexpected output type {other:?}"),
        };
        let want: Vec<f32> = x.iter().map(|v| v + v).collect();
        assert_eq!(y, want, "{units:?}");
        eprintln!("{units:?}: y = {y:?} ({:?})", out[0].dtype);
    }
}

/// IEEE 754 binary16 → binary32 for the values this test uses (normals and zero).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        sign
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}
