//! Live-GPU tests for the interop surface: P2P link attributes, context
//! limits / persisting L2, stream access-policy windows, managed memory, VMM
//! shareable handles, legacy IPC, and dma-buf.
//!
//! Capabilities differ by platform (IPC / dma-buf are Linux features, managed
//! advise / prefetch need concurrent managed access, which Windows lacks), so
//! each test accepts either success or `CUDA_ERROR_NOT_SUPPORTED` and prints
//! which it got. Any other error fails the test.

use ironaccelerator_cuda::advanced::{PhysicalAlloc, PhysicalAllocOptions, VirtualRange};
use ironaccelerator_cuda::drv::{self, Device, DeviceBuf, Stream};
use ironaccelerator_cuda::managed::{Attach, ManagedBuf, ManagedLocation};
use ironaccelerator_cuda::sys::driver as sys;
use ironaccelerator_cuda::{interop, peer};
use std::sync::Arc;

fn have_cuda() -> bool {
    matches!(Device::count(), Ok(n) if n > 0)
}

/// Serialises the tests in this file: they change context-wide state (limits,
/// peer access) and some host-access managed memory, which faults on
/// non-concurrent-access devices while another test keeps the GPU busy.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// `Some(v)` on success, `None` on `CUDA_ERROR_NOT_SUPPORTED`; panics on any
/// other error. Prints which.
fn ok_or_unsupported<T>(what: &str, r: drv::Result<T>) -> Option<T> {
    match r {
        Ok(v) => {
            println!("{what}: OK");
            Some(v)
        }
        Err(e) if e.is_not_supported() => {
            println!("{what}: NotSupported ({e})");
            None
        }
        Err(e) => panic!("{what}: unexpected error: {e}"),
    }
}

#[test]
fn capabilities_and_pci_identity() {
    let _gpu = gpu_lock();
    if !have_cuda() {
        println!("SKIPPED capabilities_and_pci_identity: no CUDA device");
        return;
    }
    for ord in 0..Device::count().unwrap() {
        let dev = Device::open(ord).unwrap();
        let caps = interop::capabilities(&dev);
        println!("device {ord} ({}): {caps:#?}", dev.name().unwrap());

        let bus = dev.pci_bus_id().unwrap();
        println!("device {ord} PCI bus id {bus}");
        assert_eq!(Device::ordinal_by_pci_bus_id(&bus).unwrap(), ord);
        // The attribute triple agrees with the string form "dddd:bb:dd.f".
        let expect = format!(
            "{:04x}:{:02x}:{:02x}",
            caps.pci_domain_id, caps.pci_bus_id, caps.pci_device_id
        );
        assert!(
            bus.to_ascii_lowercase().starts_with(&expect),
            "{bus} vs {expect}"
        );
    }
}

#[test]
fn p2p_attribute_matrix() {
    let _gpu = gpu_lock();
    if !matches!(Device::count(), Ok(n) if n >= 2) {
        println!("SKIPPED p2p_attribute_matrix: fewer than two CUDA devices");
        return;
    }
    let devs = vec![Device::open(0).unwrap(), Device::open(1).unwrap()];
    let m = peer::link_topology(&devs).unwrap();
    for (i, row) in m.iter().enumerate() {
        for (j, l) in row.iter().enumerate() {
            match l {
                None => assert_eq!(i, j),
                Some(l) => {
                    println!("P2P {i} -> {j}: {l:?}");
                    assert!(l.performance_rank >= 0);
                    // The attribute and the classic query must agree.
                    assert_eq!(
                        l.access_supported,
                        devs[i].can_access_peer(&devs[j]).unwrap()
                    );
                    if l.access_supported {
                        peer::enable(&devs[i], &devs[j]).unwrap();
                        peer::disable(&devs[i], &devs[j]).unwrap();
                        // Idempotent: disabling again is not an error.
                        peer::disable(&devs[i], &devs[j]).unwrap();
                    }
                }
            }
        }
    }
}

#[test]
fn persisting_l2_limit_round_trip() {
    let _gpu = gpu_lock();
    if !have_cuda() {
        println!("SKIPPED persisting_l2_limit_round_trip: no CUDA device");
        return;
    }
    let dev = Device::open(0).unwrap();
    let max = dev
        .attribute(sys::CUdevice_attribute::MaxPersistingL2CacheSize)
        .unwrap();
    let orig = dev.limit(sys::CUlimit::PersistingL2CacheSize).unwrap();
    println!("persisting L2: max {max} B, current {orig} B");

    let want = (max as usize) / 2;
    if ok_or_unsupported(
        "cuCtxSetLimit(PERSISTING_L2_CACHE_SIZE)",
        dev.set_limit(sys::CUlimit::PersistingL2CacheSize, want),
    )
    .is_some()
    {
        let got = dev.limit(sys::CUlimit::PersistingL2CacheSize).unwrap();
        println!("persisting L2: asked {want} B, got {got} B");
        assert!(got > 0 && got <= max as usize, "got {got}");
        ok_or_unsupported(
            "cuCtxResetPersistingL2Cache",
            dev.reset_persisting_l2_cache(),
        );
        dev.set_limit(sys::CUlimit::PersistingL2CacheSize, orig)
            .unwrap();
        assert_eq!(
            dev.limit(sys::CUlimit::PersistingL2CacheSize).unwrap(),
            orig
        );
    }

    // A plain limit round-trips everywhere.
    let stack = dev.limit(sys::CUlimit::StackSize).unwrap();
    dev.set_limit(sys::CUlimit::StackSize, stack).unwrap();
    assert_eq!(dev.limit(sys::CUlimit::StackSize).unwrap(), stack);
}

#[test]
fn access_policy_window_then_memset() {
    let _gpu = gpu_lock();
    if !have_cuda() {
        println!("SKIPPED access_policy_window_then_memset: no CUDA device");
        return;
    }
    let dev = Device::open(0).unwrap();
    let stream = Stream::new(dev.clone()).unwrap();
    let n = 1 << 20;
    let buf = DeviceBuf::<u8>::alloc(stream.clone(), n).unwrap();
    let max = dev
        .attribute(sys::CUdevice_attribute::MaxAccessPolicyWindowSize)
        .unwrap() as usize;
    let bytes = n.min(max.max(1));

    let set = ok_or_unsupported(
        "cuStreamSetAttribute(ACCESS_POLICY_WINDOW)",
        stream.set_access_policy_window(
            buf.device_ptr(),
            bytes,
            0.6,
            sys::CUaccessProperty::Persisting,
            sys::CUaccessProperty::Streaming,
        ),
    );
    if set.is_some() {
        let w = stream.access_policy_window().unwrap();
        println!("window read back: {w:?}");
        assert_eq!(w.base_ptr as usize as u64, buf.device_ptr());
        assert_eq!(w.num_bytes, bytes);
        assert_eq!(w.hitProp, sys::CUaccessProperty::Persisting);
        assert_eq!(w.missProp, sys::CUaccessProperty::Streaming);
        assert!((w.hitRatio - 0.6).abs() < 1e-6);
    }
    // Out-of-range ratio is rejected on the host.
    assert!(stream
        .set_access_policy_window(
            buf.device_ptr(),
            bytes,
            1.5,
            sys::CUaccessProperty::Normal,
            sys::CUaccessProperty::Normal,
        )
        .is_err());

    // Work on the stream runs normally under the window.
    stream.memset_d8_async(buf.device_ptr(), 0x5A, n).unwrap();
    let mut host = vec![0u8; n];
    buf.copy_to_host(&mut host).unwrap();
    stream.synchronize().unwrap();
    assert!(host.iter().all(|&b| b == 0x5A));

    if set.is_some() {
        // Clear the window again.
        stream
            .set_access_policy_window(
                0,
                0,
                0.0,
                sys::CUaccessProperty::Normal,
                sys::CUaccessProperty::Normal,
            )
            .unwrap();
    }
}

#[test]
fn managed_host_write_device_memset_host_read() {
    let _gpu = gpu_lock();
    if !have_cuda() {
        println!("SKIPPED managed_host_write_device_memset_host_read: no CUDA device");
        return;
    }
    let dev = Device::open(0).unwrap();
    let Some(mut buf) = ok_or_unsupported(
        "cuMemAllocManaged",
        ManagedBuf::<u32>::alloc(dev.clone(), 4096, Attach::Global),
    ) else {
        return;
    };
    assert!(buf.host_slice().unwrap().iter().all(|&v| v == 0));

    for (i, v) in buf.host_slice_mut().unwrap().iter_mut().enumerate() {
        *v = i as u32;
    }

    let info = interop::pointer_info(buf.device_ptr()).unwrap();
    println!("managed pointer: {info:?}");
    assert!(info.is_managed);
    assert_eq!(info.device_ordinal, 0);

    // The device overwrites the first half.
    let stream = Stream::new(dev.clone()).unwrap();
    stream
        .memset_d8_async(buf.device_ptr(), 0xAB, buf.byte_len() / 2)
        .unwrap();

    let half = buf.len() / 2;
    let host = buf.host_slice().unwrap();
    assert!(host[..half].iter().all(|&v| v == 0xABAB_ABAB));
    assert!(host[half..]
        .iter()
        .enumerate()
        .all(|(i, &v)| v == (half + i) as u32));

    // Hints and migration need concurrent managed access.
    ok_or_unsupported(
        "cuMemAdvise_v2(SET_READ_MOSTLY)",
        buf.advise(sys::CUmem_advise::SetReadMostly, ManagedLocation::Host),
    );
    ok_or_unsupported(
        "cuMemAdvise_v2(SET_PREFERRED_LOCATION, device)",
        buf.advise(
            sys::CUmem_advise::SetPreferredLocation,
            ManagedLocation::Device(&dev),
        ),
    );
    if ok_or_unsupported(
        "cuMemPrefetchAsync_v2(device)",
        buf.prefetch_to(ManagedLocation::Device(&dev), &stream),
    )
    .is_some()
    {
        stream.synchronize().unwrap();
        assert_eq!(buf.last_prefetch_location().unwrap(), 0);
        buf.prefetch_to(ManagedLocation::Host, &stream).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(buf.last_prefetch_location().unwrap(), sys::CU_DEVICE_CPU);
    }
    match buf.read_mostly() {
        Ok(v) => println!("range READ_MOSTLY = {v}"),
        Err(e) => println!("cuMemRangeGetAttribute(READ_MOSTLY): {e}"),
    }
}

/// The shareable handle type native to this OS.
fn native_handle_type() -> sys::CUmemAllocationHandleType {
    if cfg!(windows) {
        sys::CUmemAllocationHandleType::Win32
    } else {
        sys::CUmemAllocationHandleType::PosixFileDescriptor
    }
}

#[test]
fn vmm_shareable_handle_export_import_round_trip() {
    let _gpu = gpu_lock();
    if !have_cuda() {
        println!("SKIPPED vmm_shareable_handle_export_import_round_trip: no CUDA device");
        return;
    }
    let dev = Device::open(0).unwrap();
    let kind = native_handle_type();
    if !interop::supports_handle_type(&dev, kind) {
        // Without the capability the export reports NotSupported.
        let plain = PhysicalAlloc::new(dev.clone(), 1 << 20, false).unwrap();
        let e = interop::export_shareable(&plain, kind).unwrap_err();
        assert!(e.is_not_supported(), "{e}");
        println!("{kind:?} shareable handles: NotSupported ({e})");
        return;
    }

    let opts = PhysicalAllocOptions {
        handle_type: kind,
        ..Default::default()
    };
    let phys = Arc::new(PhysicalAlloc::with_options(dev.clone(), 2 << 20, &opts).unwrap());
    let bytes = phys.byte_len();
    let a = VirtualRange::map(phys.clone(), dev.clone()).unwrap();

    let handle = interop::export_shareable(&phys, kind).unwrap();
    println!("exported {kind:?} handle: {handle:?}");
    assert_eq!(handle.handle_type(), kind);

    let imported = Arc::new(interop::import_shareable(dev.clone(), &handle, bytes).unwrap());
    let b = VirtualRange::map(imported, dev.clone()).unwrap();
    assert_ne!(a.device_ptr(), b.device_ptr());

    // Write through mapping A, read through mapping B: same physical memory.
    let stream = Stream::new(dev.clone()).unwrap();
    stream.memset_d8_async(a.device_ptr(), 0xC3, bytes).unwrap();
    stream.synchronize().unwrap();
    let mut host = vec![0u8; bytes];
    let d = sys::fns().unwrap();
    dev.bind().unwrap();
    let r = unsafe { (d.cuMemcpyDtoH_v2)(host.as_mut_ptr().cast(), b.device_ptr(), bytes) };
    assert_eq!(r, sys::CUresult::Success);
    assert!(host.iter().all(|&x| x == 0xC3));

    // The mapping reports read/write access and the requested handle type.
    assert_eq!(
        interop::access_flags(&dev, a.device_ptr()).unwrap(),
        sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    );
    let allowed = interop::allowed_handle_types(a.device_ptr()).unwrap();
    assert_ne!(
        allowed & kind as u64,
        0,
        "allowed handle types {allowed:#x}"
    );

    // Retaining the allocation by address yields one of the same size.
    let retained = interop::retain_allocation(dev.clone(), a.device_ptr()).unwrap();
    assert_eq!(retained.byte_len(), bytes);
    assert_eq!(retained.handle_type(), kind);
}

#[test]
fn ipc_and_dma_buf_outcomes() {
    let _gpu = gpu_lock();
    if !have_cuda() {
        println!("SKIPPED ipc_and_dma_buf_outcomes: no CUDA device");
        return;
    }
    let dev = Device::open(0).unwrap();
    dev.bind().unwrap();
    let d = sys::fns().unwrap();
    let bytes = 2 << 20;
    let mut ptr: sys::CUdeviceptr = 0;
    assert_eq!(
        unsafe { (d.cuMemAlloc_v2)(&mut ptr, bytes) },
        sys::CUresult::Success
    );

    if let Some(h) = ok_or_unsupported("cuIpcGetMemHandle", interop::ipc_mem_handle(&dev, ptr)) {
        assert_ne!(h.to_bytes(), [0u8; sys::CU_IPC_HANDLE_SIZE]);
    }
    if let Some(ev) = ok_or_unsupported(
        "cuEventCreate(INTERPROCESS)",
        interop::IpcEvent::new(dev.clone()),
    ) {
        ok_or_unsupported("cuIpcGetEventHandle", ev.ipc_handle());
    }

    let dma = interop::dma_buf_fd(&dev, ptr, bytes, false);
    if cfg!(windows) {
        let e = dma.as_ref().unwrap_err();
        assert!(e.is_not_supported(), "dma-buf on Windows: {e}");
    }
    ok_or_unsupported("cuMemGetHandleForAddressRange(DMA_BUF_FD)", dma);

    ok_or_unsupported(
        "cuFlushGPUDirectRDMAWrites",
        interop::flush_gpu_direct_rdma_writes(&dev, sys::CUflushGPUDirectRDMAWritesScope::ToOwner),
    );

    // Pointer attributes on plain device memory.
    let info = interop::pointer_info(ptr).unwrap();
    println!("device pointer: {info:?}");
    assert_eq!(info.memory_type, sys::CUmemorytype::Device);
    assert!(!info.is_managed);
    assert_eq!(info.device_ordinal, 0);
    interop::set_sync_memops(ptr, true).unwrap();
    assert!(interop::sync_memops(ptr).unwrap());

    unsafe {
        (d.cuMemFree_v2)(ptr);
    }
}
