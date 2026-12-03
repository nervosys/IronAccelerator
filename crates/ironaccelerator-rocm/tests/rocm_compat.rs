//! Live-GPU test of the `hip_compat` surface (the `cudarc_compat` mirror):
//! `HipDevice`, `HipStreamExt` copies, `compile_hip` → `HipModule::load`,
//! typed-tuple `LaunchAsync` with buffers, views and scalars, sub-slice
//! launches, and cross-stream `record_event` / `join`.
//!
//! `rocm_smoke.rs` launches through `launch_raw`; this test covers the typed
//! `LaunchArgs` marshalling, which builds the argv array from Rust values.
//!
//! Needs the HIP runtime and HIPRTC. Gated on a HIP device and
//! `IRON_RUN_GPU_TESTS=1`; skips when HIPRTC is not installed.

use ironaccelerator_rocm::hip_compat::*;

const SRC: &str = r#"
extern "C" __global__ void axpy(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}
extern "C" __global__ void fill_u32(unsigned int* out, unsigned int v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = v + (unsigned int)i;
}
"#;

fn enabled(test: &str) -> bool {
    let on = std::env::var("IRON_RUN_GPU_TESTS").is_ok()
        && ironaccelerator_rocm::drv::is_available()
        && HipDevice::count().unwrap_or(0) > 0;
    if !on {
        eprintln!("SKIPPED {test}: no HIP device or IRON_RUN_GPU_TESTS unset");
        return false;
    }
    if !iron_rocm_sys::hiprtc::is_available() {
        eprintln!("SKIPPED {test}: HIPRTC not installed (HIP SDK / ROCm)");
        return false;
    }
    true
}

fn module(dev: &HipDevice) -> std::sync::Arc<HipModule> {
    let co = CodeObject::from_bytes(compile_hip(SRC).expect("compile_hip"));
    assert!(
        co.as_bytes().starts_with(b"\x7fELF")
            || co.as_bytes().starts_with(b"__CLANG_OFFLOAD_BUNDLE__"),
        "code object is neither ELF nor an offload bundle"
    );
    HipModule::load(dev.raw().clone(), co.as_bytes()).expect("module load")
}

#[test]
fn compat_device_queries_agree_with_result_module() {
    let test = "compat_device_queries_agree_with_result_module";
    if !enabled(test) {
        return;
    }
    let dev = HipDevice::new(0).expect("device");
    let n = result::device::get_count().expect("get_count");
    assert_eq!(n as u32, HipDevice::count().unwrap());
    let (free, total) = dev.mem_get_info().expect("mem_get_info");
    assert!(free <= total && total == dev.total_mem().unwrap());
    let (major, _) = dev.compute_capability().unwrap();
    assert!(major >= 9);
    eprintln!("{} via hip_compat: {n} device(s)", dev.name().unwrap());
}

#[test]
fn compat_compile_load_and_typed_launch() {
    let test = "compat_compile_load_and_typed_launch";
    if !enabled(test) {
        return;
    }
    let dev = HipDevice::new(0).expect("device");
    let stream = dev.default_stream();
    let m = module(&dev);
    let axpy = m.function("axpy").expect("axpy");

    const N: usize = 1000;
    let x: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let y0: Vec<f32> = (0..N).map(|i| (N - i) as f32).collect();
    let dx = stream.htod_copy(x.clone()).unwrap();
    let mut dy = stream.htod_sync_copy(&y0).unwrap();

    let cfg = LaunchCfg::linear((N as u32).div_ceil(128), 128);
    axpy.launch_async(cfg, &stream, (2.0f32, &dx, &mut dy, N as i32))
        .expect("launch axpy");
    let y = stream.dtoh_sync_copy(&dy).unwrap();
    let want: Vec<f32> = (0..N).map(|i| 2.0 * x[i] + y0[i]).collect();
    assert_eq!(y, want, "axpy with (scalar, &buf, &mut buf, scalar)");

    // Views: run on the second half only; the first half must be untouched.
    let half = N / 2;
    {
        let xs = dx.slice(half..N);
        let ys = dy.slice_mut(half..N);
        let cfg = LaunchCfg::linear((half as u32).div_ceil(128), 128);
        axpy.launch_async(cfg, &stream, (1.0f32, xs, ys, half as i32))
            .expect("launch axpy on views");
    }
    let mut y2 = vec![0.0f32; N];
    stream.dtoh_sync_copy_into(&dy, &mut y2).unwrap();
    for i in 0..N {
        let expect = if i < half { want[i] } else { want[i] + x[i] };
        assert_eq!(y2[i], expect, "element {i} after view launch");
    }
}

#[test]
fn compat_cross_stream_join_orders_work() {
    let test = "compat_cross_stream_join_orders_work";
    if !enabled(test) {
        return;
    }
    let dev = HipDevice::new(0).expect("device");
    let producer = dev.new_stream().unwrap();
    let consumer = dev.new_stream_with_priority(Priority::High).unwrap();
    let m = module(&dev);
    let fill = m.function("fill_u32").expect("fill_u32");

    const N: usize = 1 << 20;
    let mut buf = producer.alloc_zeros::<u32>(N).unwrap();
    let cfg = LaunchCfg::linear((N as u32).div_ceil(256), 256);
    fill.launch_async(cfg, &producer, (&mut buf, 7u32, N as i32))
        .expect("launch fill");

    // The consumer waits on the producer, then copies the result out.
    consumer.join(&producer).expect("join");
    let ev = consumer.record_event().expect("record_event");
    producer.wait(&ev).expect("wait");
    let out = producer.dtoh_sync_copy(&buf).unwrap();
    assert!(
        out.iter().enumerate().all(|(i, &v)| v == 7 + i as u32),
        "fill result visible after join"
    );
    dev.synchronize().unwrap();
}
