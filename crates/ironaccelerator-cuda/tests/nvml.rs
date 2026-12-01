//! Live NVML tests. Run unprivileged: setters must come back Ok or
//! NoPermission, and any setter that succeeds is reset immediately so no
//! hardware state is left changed.

use ironaccelerator_cuda::drv::Device;
use ironaccelerator_cuda::nvml::{
    ClockId, ClockType, EccCounterType, MemoryErrorType, Nvml, NvmlDevice, NvmlError, P2pCap,
    PcieCounter, TemperatureThreshold,
};

fn nvml_or_skip(test: &str) -> Option<Nvml> {
    match Nvml::init() {
        Ok(n) => Some(n),
        Err(e) => {
            eprintln!("SKIPPED {test}: {e}");
            None
        }
    }
}

/// Print a getter's outcome. Ok values must satisfy `sane`; errors must be
/// "not supported". Returns `true` when the value was read.
fn report<T: std::fmt::Debug>(
    what: &str,
    r: Result<T, NvmlError>,
    sane: impl FnOnce(&T) -> bool,
) -> bool {
    match r {
        Ok(v) => {
            assert!(sane(&v), "{what}: value out of range: {v:?}");
            println!("  {what:<40} = {v:?}");
            true
        }
        Err(e) if e.is_not_supported() => {
            println!("  {what:<40}   NotSupported ({e})");
            false
        }
        Err(e) => panic!("{what}: unexpected error: {e}"),
    }
}

#[test]
fn init_and_count_match_cuda() {
    let Some(nvml) = nvml_or_skip("init_and_count_match_cuda") else {
        return;
    };
    let n = nvml.device_count().unwrap();
    println!("nvml devices: {n}");
    report("driver_version", nvml.driver_version(), |s| !s.is_empty());
    report("nvml_version", nvml.nvml_version(), |s| !s.is_empty());
    report("cuda_driver_version", nvml.cuda_driver_version(), |&v| {
        v >= 1000
    });
    match Device::count() {
        // NVML ignores CUDA_VISIBLE_DEVICES; CUDA can only see a subset.
        Ok(c) if std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() => assert_eq!(c, n),
        Ok(c) => assert!(c <= n),
        Err(e) => eprintln!("CUDA unavailable ({e}); count not cross-checked"),
    }
}

#[test]
fn every_getter_is_ok_or_not_supported() {
    let Some(nvml) = nvml_or_skip("every_getter_is_ok_or_not_supported") else {
        return;
    };
    if nvml.device_count().unwrap() == 0 {
        eprintln!("SKIPPED every_getter_is_ok_or_not_supported: no NVML devices");
        return;
    }
    let d = nvml.device(0).unwrap();
    println!("device 0:");
    report("name", d.name(), |s| !s.is_empty());
    report("uuid", d.uuid(), |s| s.starts_with("GPU-"));
    report("serial", d.serial(), |_| true);
    report("board_part_number", d.board_part_number(), |_| true);
    report("vbios_version", d.vbios_version(), |s| !s.is_empty());
    report("index", d.index(), |&i| i == 0);
    let pci = d.pci_info();
    if let Ok(p) = &pci {
        // Round-trip through the bus-id lookup.
        assert_eq!(NvmlDevice::by_pci_bus_id(&p.bus_id).unwrap(), d);
    }
    report("pci_info", pci, |p| p.pci_device_id & 0xffff == 0x10de);
    report(
        "cuda_compute_capability",
        d.cuda_compute_capability(),
        |c| c.0 >= 3,
    );

    report("temperature_c", d.temperature_c(), |&t| {
        (1..120).contains(&t)
    });
    for th in [
        TemperatureThreshold::Shutdown,
        TemperatureThreshold::Slowdown,
        TemperatureThreshold::GpuMax,
        TemperatureThreshold::MemMax,
    ] {
        report(
            &format!("temperature_threshold_c({th:?})"),
            d.temperature_threshold_c(th),
            |&t| t < 200,
        );
    }
    report("num_fans", d.num_fans(), |&n| n < 16);
    report("fan_speed_pct", d.fan_speed_pct(), |&p| p <= 200);
    report("fan_speed_pct_of(0)", d.fan_speed_pct_of(0), |&p| p <= 200);

    report("power_usage_mw", d.power_usage_mw(), |&p| p > 0);
    report("power_limit_mw", d.power_limit_mw(), |&p| p > 0);
    report(
        "power_limit_constraints_mw",
        d.power_limit_constraints_mw(),
        |&(lo, hi)| lo <= hi && hi > 0,
    );
    report("default_power_limit_mw", d.default_power_limit_mw(), |&p| {
        p > 0
    });
    report(
        "enforced_power_limit_mw",
        d.enforced_power_limit_mw(),
        |&p| p > 0,
    );
    report("total_energy_mj", d.total_energy_mj(), |&e| e > 0);
    report("pstate", d.pstate(), |p| p.raw() <= 15);

    for ty in [ClockType::Graphics, ClockType::Sm, ClockType::Mem] {
        report(&format!("clock_mhz({ty:?})"), d.clock_mhz(ty), |&c| c > 0);
        report(
            &format!("max_clock_mhz({ty:?})"),
            d.max_clock_mhz(ty),
            |&c| c > 0,
        );
        report(
            &format!("clock_mhz_by_id({ty:?}, CustomerBoostMax)"),
            d.clock_mhz_by_id(ty, ClockId::CustomerBoostMax),
            |&c| c > 0,
        );
        report(
            &format!("application_clock_mhz({ty:?})"),
            d.application_clock_mhz(ty),
            |&c| c > 0,
        );
        report(
            &format!("default_application_clock_mhz({ty:?})"),
            d.default_application_clock_mhz(ty),
            |&c| c > 0,
        );
    }
    report("throttle_reasons", d.throttle_reasons(), |_| true);
    report(
        "supported_throttle_reasons",
        d.supported_throttle_reasons(),
        |r| !r.is_empty(),
    );

    report("utilization", d.utilization(), |u| {
        u.gpu <= 100 && u.memory <= 100
    });
    report("memory_info", d.memory_info(), |m| {
        m.total > 0 && m.free <= m.total && m.used <= m.total
    });
    report("bar1_memory", d.bar1_memory(), |b| b.total > 0);

    report("pcie_link", d.pcie_link(), |l| {
        (1..=7).contains(&l.max_gen) && l.current_gen <= l.max_gen && l.max_width > 0
    });
    report(
        "pcie_throughput_kbps(Tx)",
        d.pcie_throughput_kbps(PcieCounter::TxBytes),
        |_| true,
    );
    report(
        "pcie_throughput_kbps(Rx)",
        d.pcie_throughput_kbps(PcieCounter::RxBytes),
        |_| true,
    );
    report("pcie_speed_mbps", d.pcie_speed_mbps(), |&s| s > 0);

    report("ecc_mode", d.ecc_mode(), |_| true);
    report(
        "ecc_errors(Uncorrected, Volatile)",
        d.ecc_errors(MemoryErrorType::Uncorrected, EccCounterType::VolatileEcc),
        |_| true,
    );
    report(
        "memory_error_count(Corrected, Aggregate, Dram)",
        d.memory_error_count(
            MemoryErrorType::Corrected,
            EccCounterType::AggregateEcc,
            ironaccelerator_cuda::nvml::MemoryLocation::Dram,
        ),
        |_| true,
    );

    // NVLink: an inactive or absent link is NotSupported / InvalidArgument on
    // boards without NVLink; only "not supported" is acceptable for link 0.
    report("nvlink_state(0)", d.nvlink_state(0), |_| true);
    report("nvlink_version(0)", d.nvlink_version(0), |_| true);
    report(
        "nvlink_capability(0, P2pSupported)",
        d.nvlink_capability(
            0,
            ironaccelerator_cuda::nvml::NvLinkCapability::P2pSupported,
        ),
        |_| true,
    );
    report(
        "nvlink_remote_pci_info(0)",
        d.nvlink_remote_pci_info(0),
        |_| true,
    );

    report("mig_mode", d.mig_mode(), |_| true);
    report("compute_mode", d.compute_mode(), |m| m.name().is_some());
    report("persistence_mode", d.persistence_mode(), |_| true);
    report(
        "compute_processes (count)",
        d.compute_processes().map(|p| p.len()),
        |_| true,
    );
}

#[test]
fn from_cuda_maps_each_device_by_uuid() {
    let Some(_nvml) = nvml_or_skip("from_cuda_maps_each_device_by_uuid") else {
        return;
    };
    let n = match Device::count() {
        Ok(n) if n > 0 => n,
        _ => {
            eprintln!("SKIPPED from_cuda_maps_each_device_by_uuid: no CUDA devices");
            return;
        }
    };
    for i in 0..n {
        let cu = Device::open(i).unwrap();
        let nv = NvmlDevice::from_cuda(&cu).unwrap();
        let expect = ironaccelerator_cuda::nvml::format_gpu_uuid(&cu.uuid().unwrap().bytes);
        let got = nv.uuid().unwrap();
        println!("cuda {i} -> nvml {:?} {got}", nv.index());
        assert_eq!(got, expect);
        assert_eq!(cu.name().unwrap(), nv.name().unwrap());
    }
}

#[test]
fn p2p_status_between_first_two_devices() {
    let Some(nvml) = nvml_or_skip("p2p_status_between_first_two_devices") else {
        return;
    };
    if nvml.device_count().unwrap() < 2 {
        eprintln!("SKIPPED p2p_status_between_first_two_devices: fewer than 2 GPUs");
        return;
    }
    let a = nvml.device(0).unwrap();
    let b = nvml.device(1).unwrap();
    for cap in [
        P2pCap::Read,
        P2pCap::Write,
        P2pCap::Atomics,
        P2pCap::Nvlink,
        P2pCap::Pci,
    ] {
        report(
            &format!("p2p_status(0, 1, {cap:?})"),
            a.p2p_status(&b, cap),
            |s| s.name().is_some(),
        );
    }
}

#[test]
fn setters_need_privilege_and_leave_no_trace() {
    let Some(nvml) = nvml_or_skip("setters_need_privilege_and_leave_no_trace") else {
        return;
    };
    if nvml.device_count().unwrap() == 0 {
        eprintln!("SKIPPED setters_need_privilege_and_leave_no_trace: no NVML devices");
        return;
    }
    let d = nvml.device(0).unwrap();

    let ok_or_denied = |what: &str, r: Result<(), NvmlError>| -> bool {
        match r {
            Ok(()) => {
                println!("  {what}: Ok (privileged)");
                true
            }
            Err(e) if e.is_no_permission() || e.is_not_supported() => {
                println!("  {what}: {e}");
                false
            }
            Err(e) => panic!("{what}: unexpected error: {e}"),
        }
    };

    // Locked GPU clocks: request the current max range, then reset at once.
    let max = d.max_clock_mhz(ClockType::Graphics).unwrap_or(0);
    if max > 0 && ok_or_denied("set_locked_clocks", d.set_locked_clocks(max / 2, max)) {
        d.reset_locked_clocks().expect("reset_locked_clocks");
    }

    // Power limit: re-apply the current limit (a no-op if it succeeds).
    if let Ok(cur) = d.power_limit_mw() {
        let _ = ok_or_denied("set_power_limit_mw(current)", d.set_power_limit_mw(cur));
        if let Ok(after) = d.power_limit_mw() {
            assert_eq!(after, cur, "power limit must be unchanged");
        }
    }
}
