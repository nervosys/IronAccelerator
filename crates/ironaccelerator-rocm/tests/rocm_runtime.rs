//! Live-GPU test of the HIP runtime path that needs no compiler: device
//! queries, allocation, host/device and device/device copies, memset,
//! streams, timing events and the `MemPool`.
//!
//! The AMD display driver ships the HIP runtime (`amdhip64_6.dll` on
//! Windows) but not HIPRTC, which comes only with the HIP SDK / ROCm. This
//! test therefore runs on any machine with an AMD GPU and a current driver,
//! including integrated Radeon graphics, whereas `rocm_smoke.rs` additionally
//! needs HIPRTC.
//!
//! Gated like `rocm_smoke.rs`: a HIP device **and** `IRON_RUN_GPU_TESTS=1`.
//!
//! The attribute checks matter beyond this crate: `HipDeviceAttribute` once
//! carried CUDA's `CUdevice_attribute` numbers (fixed in 3.0.1), which asked
//! HIP for unrelated attributes. Values that every AMD GPU must report
//! (warp size 32 or 64, 1024 threads per block, a gfx9+ architecture) catch
//! that class of error on real hardware.

use std::sync::Arc;

use iron_rocm_sys::hip::HipDeviceAttribute as A;
use ironaccelerator_rocm::drv::{Device, DeviceBuf, Event, Stream};
use ironaccelerator_rocm::pool::MemPool;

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

#[test]
fn device_queries_report_amd_values() {
    if !gpu_enabled("device_queries_report_amd_values") {
        return;
    }
    let (dev, _stream) = open();
    let name = dev.name().expect("name");
    let (major, minor) = dev.compute_capability().expect("compute capability");
    let attr = |a: A| dev.attribute(a).unwrap_or_else(|e| panic!("{a:?}: {e}"));
    let warp = attr(A::WarpSize);
    let cus = attr(A::MultiprocessorCount);
    let tpb = attr(A::MaxThreadsPerBlock);
    let block_x = attr(A::MaxBlockDimX);
    let smem = attr(A::MaxSharedMemoryPerBlock);
    let clock_khz = attr(A::ClockRate);
    let total = dev.total_mem().expect("total mem");
    let (free, total_info) = dev.mem_get_info().expect("mem info");
    eprintln!(
        "HIP device 0: {name} | arch {major}.{minor} | warp {warp} | CUs {cus} | \
         {tpb} threads/block (x<={block_x}) | {smem} B LDS/block | {} MHz | \
         {:.2} GiB total, {:.2} GiB free",
        clock_khz / 1000,
        total as f64 / (1u64 << 30) as f64,
        free as f64 / (1u64 << 30) as f64,
    );

    assert!(warp == 32 || warp == 64, "warp size {warp}");
    assert_eq!(tpb, 1024, "max threads per block");
    assert_eq!(block_x, 1024, "max block dim x");
    assert!(
        major >= 9,
        "gfx major {major} (every HIP-capable GPU is gfx9+)"
    );
    assert!(cus > 0, "compute units {cus}");
    assert!(smem >= 32 * 1024, "LDS per block {smem}");
    assert!(clock_khz > 100_000, "clock {clock_khz} kHz");
    assert!(
        total > 0 && free <= total_info,
        "memory {free}/{total_info}"
    );
}

#[test]
fn buffer_copies_memset_and_clone() {
    if !gpu_enabled("buffer_copies_memset_and_clone") {
        return;
    }
    let (_dev, stream) = open();
    const N: usize = 1 << 16;
    let input: Vec<f32> = (0..N).map(|i| i as f32 * 0.5).collect();

    let buf = DeviceBuf::from_host(stream.clone(), &input).expect("from_host");
    let mut out = vec![0.0f32; N];
    buf.copy_to_host_sync(&mut out).expect("d2h");
    assert_eq!(out, input, "H2D/D2H round trip");

    let clone = buf.try_clone().expect("d2d clone");
    let mut out2 = vec![0.0f32; N];
    clone.copy_to_host_sync(&mut out2).expect("d2h clone");
    assert_eq!(out2, input, "D2D copy");

    let mut z = DeviceBuf::<f32>::from_host(stream.clone(), &input).expect("from_host");
    z.zero_in_place().expect("memset");
    let mut out3 = vec![1.0f32; N];
    z.copy_to_host_sync(&mut out3).expect("d2h zeroed");
    assert!(out3.iter().all(|&v| v == 0.0), "memset to zero");

    let zeros = DeviceBuf::<u32>::alloc_zeros(stream.clone(), 4096).expect("alloc_zeros");
    let mut out4 = vec![7u32; 4096];
    zeros.copy_to_host_sync(&mut out4).expect("d2h zeros");
    assert!(out4.iter().all(|&v| v == 0), "alloc_zeros");
}

#[test]
fn timing_events_measure_a_copy() {
    if !gpu_enabled("timing_events_measure_a_copy") {
        return;
    }
    let (dev, stream) = open();
    let src = vec![1u8; 64 << 20];
    let mut buf = DeviceBuf::<u8>::alloc(stream.clone(), src.len()).expect("alloc");
    let start = Event::new_timing(dev.clone()).expect("event");
    let end = Event::new_timing(dev.clone()).expect("event");
    start.record(&stream).expect("record start");
    buf.copy_from_host(&src).expect("h2d async");
    end.record(&stream).expect("record end");
    end.synchronize().expect("sync");
    let ms = Event::elapsed_ms(&start, &end).expect("elapsed");
    eprintln!(
        "64 MiB H2D: {ms:.3} ms ({:.2} GB/s)",
        src.len() as f64 / (ms as f64 * 1e6)
    );
    assert!(ms > 0.0, "elapsed {ms} ms");
}

#[test]
fn mempool_round_trip_and_reuse() {
    if !gpu_enabled("mempool_round_trip_and_reuse") {
        return;
    }
    let (_dev, stream) = open();
    let pool = MemPool::new(stream.clone());
    const N: usize = 4096;
    let input: Vec<f32> = (0..N).map(|i| i as f32).collect();

    let first_ptr = {
        let mut b = pool.alloc::<f32>(N).expect("pool alloc");
        b.copy_from_host(&input).expect("h2d");
        let mut out = vec![0.0f32; N];
        b.copy_to_host(&mut out).expect("d2h");
        stream.synchronize().expect("sync");
        assert_eq!(out, input, "pool round trip");
        b.device_ptr()
    };
    // Same size class again: the freed block should come back from the cache.
    let b2 = pool.alloc::<f32>(N).expect("pool alloc again");
    assert_eq!(b2.device_ptr(), first_ptr, "pool reused the freed block");

    let z = pool.alloc_zeros::<u32>(N).expect("pool alloc_zeros");
    let mut out = vec![9u32; N];
    z.copy_to_host(&mut out).expect("d2h zeros");
    stream.synchronize().expect("sync");
    assert!(out.iter().all(|&v| v == 0), "pool alloc_zeros");
}
