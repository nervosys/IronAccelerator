//! Live-GPU test of the hipBLAS and hipBLASLt wrappers: each GEMM is checked
//! against a CPU reference.
//!
//! Needs the HIP runtime plus hipBLAS / hipBLASLt (ROCm on Linux, the HIP SDK
//! on Windows). Gated like the other live tests: a HIP device **and**
//! `IRON_RUN_GPU_TESTS=1`. A missing library skips; hipBLASLt also skips on
//! GPUs it has no kernels for (the Windows HIP SDK 7.2 covers RDNA3 and
//! later; Linux ROCm also covers Instinct).

use std::sync::Arc;

use ironaccelerator_rocm::blas::{
    self, Blas, BlasLt, ComputeType, DType, MatmulDesc, MatrixLayout, Op, Preference,
    HIPBLAS_GEMM_DEFAULT,
};
use ironaccelerator_rocm::drv::{Device, DeviceBuf, Stream};

const M: usize = 64;
const N: usize = 48;
const K: usize = 32;

fn gpu_enabled(test: &str) -> bool {
    let on = std::env::var("IRON_RUN_GPU_TESTS").is_ok()
        && ironaccelerator_rocm::drv::is_available()
        && Device::count().unwrap_or(0) > 0;
    if !on {
        eprintln!("SKIPPED {test}: no HIP device or IRON_RUN_GPU_TESTS unset");
    }
    on
}

fn open() -> (Arc<Device>, Arc<Stream>) {
    let dev = Device::open(0).expect("open device 0");
    dev.bind().expect("bind");
    let stream = Stream::new(dev.clone()).expect("stream");
    (dev, stream)
}

/// Column-major operands with small integer values, so f32 sums are exact.
fn operands<T: From<i8>>() -> (Vec<T>, Vec<T>) {
    let a = (0..M * K).map(|i| T::from((i % 7) as i8 - 3)).collect();
    let b = (0..K * N).map(|i| T::from((i % 5) as i8 - 2)).collect();
    (a, b)
}

/// `C = A · B`, column-major, `A` is `M×K`, `B` is `K×N`.
fn reference(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; M * N];
    for j in 0..N {
        for i in 0..M {
            c[i + j * M] = (0..K).map(|p| a[i + p * M] * b[p + j * K]).sum();
        }
    }
    c
}

fn reference_f32() -> Vec<f32> {
    let (a, b) = operands::<f64>();
    reference(&a, &b).into_iter().map(|v| v as f32).collect()
}

fn blas(test: &str, stream: &Arc<Stream>) -> Option<Arc<Blas>> {
    if !iron_rocm_sys::hipblas::is_available() {
        eprintln!("SKIPPED {test}: hipBLAS not installed (HIP SDK / ROCm)");
        return None;
    }
    let h = blas::blas_handle_for(stream).expect("hipblas handle");
    match h.version() {
        Ok(v) => eprintln!("hipBLAS version {v}"),
        Err(e) => eprintln!("hipBLAS version: {e}"),
    }
    Some(h)
}

#[test]
fn hipblas_sgemm_matches_reference() {
    let test = "hipblas_sgemm_matches_reference";
    if !gpu_enabled(test) {
        return;
    }
    let (_dev, stream) = open();
    let Some(h) = blas(test, &stream) else { return };
    let (a, b) = operands::<f32>();
    let da = DeviceBuf::from_host(stream.clone(), &a).unwrap();
    let db = DeviceBuf::from_host(stream.clone(), &b).unwrap();
    let dc = DeviceBuf::<f32>::alloc_zeros(stream.clone(), M * N).unwrap();
    unsafe {
        h.sgemm(
            Op::N,
            Op::N,
            M as i32,
            N as i32,
            K as i32,
            1.0,
            da.device_ptr(),
            M as i32,
            db.device_ptr(),
            K as i32,
            0.0,
            dc.device_ptr(),
            M as i32,
        )
        .expect("hipblasSgemm");
    }
    let mut c = vec![0.0f32; M * N];
    dc.copy_to_host_sync(&mut c).unwrap();
    assert_eq!(c, reference_f32());
}

#[test]
fn hipblas_dgemm_matches_reference() {
    let test = "hipblas_dgemm_matches_reference";
    if !gpu_enabled(test) {
        return;
    }
    let (_dev, stream) = open();
    let Some(h) = blas(test, &stream) else { return };
    let (a, b) = operands::<f64>();
    let da = DeviceBuf::from_host(stream.clone(), &a).unwrap();
    let db = DeviceBuf::from_host(stream.clone(), &b).unwrap();
    let dc = DeviceBuf::<f64>::alloc_zeros(stream.clone(), M * N).unwrap();
    unsafe {
        h.dgemm(
            Op::N,
            Op::N,
            M as i32,
            N as i32,
            K as i32,
            1.0,
            da.device_ptr(),
            M as i32,
            db.device_ptr(),
            K as i32,
            0.0,
            dc.device_ptr(),
            M as i32,
        )
        .expect("hipblasDgemm");
    }
    let mut c = vec![0.0f64; M * N];
    dc.copy_to_host_sync(&mut c).unwrap();
    assert_eq!(c, reference(&a, &b));
}

/// `hipblasGemmEx` with an `f32` compute type. Before 3.2.2 the compute type
/// was bound as `hipDataType`, so this request reached hipBLAS as
/// `HIPBLAS_COMPUTE_16F`.
#[test]
fn hipblas_gemm_ex_f32_compute() {
    let test = "hipblas_gemm_ex_f32_compute";
    if !gpu_enabled(test) {
        return;
    }
    let (_dev, stream) = open();
    let Some(h) = blas(test, &stream) else { return };
    let (a, b) = operands::<f32>();
    let da = DeviceBuf::from_host(stream.clone(), &a).unwrap();
    let db = DeviceBuf::from_host(stream.clone(), &b).unwrap();
    // Non-zero C with beta = 0.5 also exercises the beta path.
    let c0 = vec![2.0f32; M * N];
    let dc = DeviceBuf::from_host(stream.clone(), &c0).unwrap();
    let (alpha, beta) = (1.0f32, 0.5f32);
    unsafe {
        h.gemm_ex(
            Op::N,
            Op::N,
            M as i32,
            N as i32,
            K as i32,
            &alpha.to_ne_bytes(),
            da.device_ptr(),
            DType::R32F,
            M as i32,
            db.device_ptr(),
            DType::R32F,
            K as i32,
            &beta.to_ne_bytes(),
            dc.device_ptr(),
            DType::R32F,
            M as i32,
            ComputeType::F32,
            HIPBLAS_GEMM_DEFAULT,
        )
        .expect("hipblasGemmEx");
    }
    let mut c = vec![0.0f32; M * N];
    dc.copy_to_host_sync(&mut c).unwrap();
    let want: Vec<f32> = reference_f32().into_iter().map(|v| v + 1.0).collect();
    assert_eq!(c, want);
}

#[test]
fn hipblaslt_matmul_matches_reference() {
    let test = "hipblaslt_matmul_matches_reference";
    if !gpu_enabled(test) {
        return;
    }
    if !iron_rocm_sys::hipblaslt::is_available() {
        eprintln!("SKIPPED {test}: hipBLASLt not installed (HIP SDK / ROCm)");
        return;
    }
    let (dev, stream) = open();
    let lt = match BlasLt::new(dev.clone()) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("SKIPPED {test}: hipblasLtCreate failed ({e}); GPU likely unsupported");
            return;
        }
    };
    let desc = MatmulDesc::new(ComputeType::F32, DType::R32F).expect("desc");
    let la = MatrixLayout::new(DType::R32F, M as u64, K as u64, M as i64).unwrap();
    let lb = MatrixLayout::new(DType::R32F, K as u64, N as u64, K as i64).unwrap();
    let lc = MatrixLayout::new(DType::R32F, M as u64, N as u64, M as i64).unwrap();
    let ld = MatrixLayout::new(DType::R32F, M as u64, N as u64, M as i64).unwrap();
    const WS: usize = 4 << 20;
    let mut pref = Preference::new().unwrap();
    pref.set_max_workspace(WS).unwrap();
    let algo = match blas::heuristic(&lt, &desc, &la, &lb, &lc, &ld, &pref) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("SKIPPED {test}: no hipBLASLt kernel for this GPU ({e})");
            return;
        }
    };
    let (a, b) = operands::<f32>();
    let da = DeviceBuf::from_host(stream.clone(), &a).unwrap();
    let db = DeviceBuf::from_host(stream.clone(), &b).unwrap();
    let dd = DeviceBuf::<f32>::alloc_zeros(stream.clone(), M * N).unwrap();
    let mut ws = DeviceBuf::<u8>::alloc(stream.clone(), WS.max(algo.workspace_size)).unwrap();
    let (alpha, beta) = (1.0f32, 0.0f32);
    unsafe {
        blas::matmul(
            &lt,
            &desc,
            &alpha.to_ne_bytes(),
            &beta.to_ne_bytes(),
            da.device_ptr(),
            &la,
            db.device_ptr(),
            &lb,
            dd.device_ptr(),
            &lc,
            dd.device_ptr(),
            &ld,
            Some(&algo),
            Some(&mut ws),
            &stream,
        )
        .expect("hipblasLtMatmul");
    }
    let mut d = vec![0.0f32; M * N];
    dd.copy_to_host_sync(&mut d).unwrap();
    assert_eq!(d, reference_f32());
}
