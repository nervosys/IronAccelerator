//! Live-GPU tests for the P2P diagnostics in `peer`: the readiness report,
//! the peer-access probe and the peer bandwidth probe. Skip (with a
//! `SKIPPED` line) when no CUDA device is present.

use ironaccelerator_cuda::drv::Device;
use ironaccelerator_cuda::nvml::NvmlDevice;
use ironaccelerator_cuda::peer::{self, BandwidthOptions, CopyPath, P2pFinding};
use std::sync::Arc;

/// Serialises the tests in this file: the bandwidth probe saturates the PCIe
/// link, and the peer-access probe toggles context state.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn devices(func: &str, min: u32) -> Option<Vec<Arc<Device>>> {
    let n = match Device::count() {
        Ok(n) => n,
        Err(e) => {
            println!("SKIPPED {func}: CUDA unavailable ({e})");
            return None;
        }
    };
    if n < min {
        println!("SKIPPED {func}: needs {min} CUDA device(s), found {n}");
        return None;
    }
    Some((0..n).map(|i| Device::open(i).unwrap()).collect())
}

#[test]
fn readiness_report_single_device() {
    let _gpu = gpu_lock();
    let Some(devs) = devices("readiness_report_single_device", 1) else {
        return;
    };
    let report = peer::readiness(&devs[..1]).unwrap();
    println!("{report}");
    assert_eq!(report.devices.len(), 1);
    assert!(report.pairs.is_empty());
    let d = &report.devices[0];
    assert!(d.framebuffer_bytes > 0);
    if report.nvml_available {
        let bar1 = d.bar1_bytes.expect("NVML reports BAR1");
        assert!(bar1 > 0);
        assert_eq!(d.bar1_covers_framebuffer, Some(bar1 >= d.framebuffer_bytes));
    }
    // One GPU has no peer to talk to: no P2P findings.
    assert!(
        !report.has_warnings(),
        "unexpected findings: {:?}",
        report.findings()
    );
}

#[test]
fn readiness_report_all_devices() {
    let _gpu = gpu_lock();
    let Some(devs) = devices("readiness_report_all_devices", 2) else {
        return;
    };
    let report = peer::readiness(&devs).unwrap();
    println!("{report}");
    let n = devs.len();
    assert_eq!(report.devices.len(), n);
    assert_eq!(report.pairs.len(), n * (n - 1));

    for p in &report.pairs {
        let cuda = peer::can_access(&devs[p.src as usize], &devs[p.dst as usize]).unwrap();
        assert_eq!(p.link.access_supported, cuda);
        if report.nvml_available {
            assert!(p.nvml_read.is_some());
        }
        // NVML documents the topology query as Linux-only.
        if !cfg!(target_os = "linux") {
            assert!(p.topology.is_none());
        }
    }

    // Every blocked pair is a finding.
    let blocked = report
        .findings()
        .iter()
        .filter(|f| matches!(f, P2pFinding::PeerAccessBlocked { .. }))
        .count();
    let blocked_pairs = report
        .pairs
        .iter()
        .filter(|p| p.src < p.dst)
        .filter(|p| {
            !p.link.access_supported || !report.pair(p.dst, p.src).unwrap().link.access_supported
        })
        .count();
    assert_eq!(blocked, blocked_pairs);

    // BAR1 smaller than the framebuffer is always flagged on a multi-GPU host.
    for d in &report.devices {
        if d.bar1_covers_framebuffer == Some(false) {
            assert!(report.findings().iter().any(|f| matches!(
                f,
                P2pFinding::Bar1SmallerThanFramebuffer { ordinal, .. } if *ordinal == d.ordinal
            )));
        }
    }
}

#[test]
fn topology_query_is_cleanly_unsupported_off_linux() {
    let _gpu = gpu_lock();
    let Some(devs) = devices("topology_query_is_cleanly_unsupported_off_linux", 2) else {
        return;
    };
    let (Ok(a), Ok(b)) = (
        NvmlDevice::from_cuda(&devs[0]),
        NvmlDevice::from_cuda(&devs[1]),
    ) else {
        println!("SKIPPED topology_query_is_cleanly_unsupported_off_linux: NVML unavailable");
        return;
    };
    match a.topology_common_ancestor(&b) {
        Ok(level) => {
            println!("topology 0<->1: {}", peer::topology_name(level));
            assert!(cfg!(target_os = "linux"));
        }
        Err(e) => {
            println!("topology 0<->1: {e}");
            if !cfg!(target_os = "linux") {
                assert!(e.is_not_supported(), "{e}");
            }
        }
    }
}

#[test]
fn peer_access_probe_restores_state() {
    let _gpu = gpu_lock();
    let Some(devs) = devices("peer_access_probe_restores_state", 2) else {
        return;
    };
    let (a, b) = (&devs[0], &devs[1]);
    let before = peer::is_enabled(a, b).unwrap();
    assert_eq!(
        peer::is_enabled(a, b).unwrap(),
        before,
        "probe changed state"
    );
    if !peer::can_access(a, b).unwrap() {
        assert!(!before);
    }
}

#[test]
fn bandwidth_rejects_same_device_and_empty_copies() {
    let _gpu = gpu_lock();
    let Some(devs) = devices("bandwidth_rejects_same_device_and_empty_copies", 1) else {
        return;
    };
    assert!(peer::bandwidth(&devs[0], &devs[0], &BandwidthOptions::default()).is_err());
    if devs.len() >= 2 {
        let zero = BandwidthOptions {
            bytes: 0,
            ..Default::default()
        };
        assert!(peer::bandwidth(&devs[0], &devs[1], &zero).is_err());
    }
}

#[test]
fn bandwidth_between_first_two_devices() {
    let _gpu = gpu_lock();
    let Some(devs) = devices("bandwidth_between_first_two_devices", 2) else {
        return;
    };
    let (a, b) = (&devs[0], &devs[1]);
    let enabled_before = peer::is_enabled(b, a).unwrap() || peer::is_enabled(a, b).unwrap();
    let opts = BandwidthOptions {
        bytes: 64 << 20,
        iters: 10,
        warmup: 2,
        bidirectional: true,
    };
    let bw = peer::bandwidth(a, b, &opts).unwrap();
    println!("{bw}");
    let back = peer::bandwidth(b, a, &opts).unwrap();
    println!("{back}");

    for r in [&bw, &back] {
        assert_eq!(r.peer_access_enabled, enabled_before);
        assert_eq!(
            r.path,
            if enabled_before {
                CopyPath::Direct
            } else {
                CopyPath::Staged
            }
        );
        assert!(r.gbps > 0.5, "implausibly low bandwidth: {r}");
        assert!(r.gbps < 2000.0, "implausibly high bandwidth: {r}");
        assert!(r.per_copy_us > 0.0);
        assert!(r.bidirectional_gbps.is_some_and(|g| g > 0.5), "{r}");
    }
    // The probe leaves peer access as it found it.
    let enabled_after = peer::is_enabled(b, a).unwrap() || peer::is_enabled(a, b).unwrap();
    assert_eq!(enabled_after, enabled_before);

    // The device buffers were freed: a second run still works.
    peer::bandwidth(a, b, &BandwidthOptions::default()).unwrap();
}
