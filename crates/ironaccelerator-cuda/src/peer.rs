//! Peer access management between CUDA devices — NVLink / PCIe — and
//! userspace P2P diagnostics.
//!
//! Besides the access primitives ([`can_access`], [`enable`], [`link`], …)
//! this module has two diagnostics for multi-GPU hosts:
//!
//! - [`bandwidth`] times peer copies between two devices and reports which
//!   path the driver took (direct peer copy, or staged through host memory).
//! - [`readiness`] gathers what CUDA, NVML and (on Linux) the kernel report
//!   about each device and pair into a [`P2pReport`], with a list of
//!   [`P2pFinding`]s for the failure modes that only show from userspace:
//!   P2P blocked by the driver's product policy, a BAR1 aperture too small
//!   for persistent peer mappings, pairs whose path crosses the CPU (which
//!   NCCL will not use for P2P by default), and an IOMMU in translated mode.
//!
//! Both only observe. Neither sets environment variables, writes driver
//! configuration, or reloads modules; [`bandwidth`] leaves peer access as it
//! found it.

use crate::drv::{self, Device, DeviceBuf, Event, Stream, TimingEvent};
use crate::events::Timer;
use crate::nvml::{NvmlDevice, P2pCap, P2pStatus, TopologyLevel};
use iron_cuda_sys::driver::{CUdevice_P2PAttribute, CUresult};
use ironaccelerator_core::{Error, Result};
use std::fmt;
use std::sync::Arc;

/// `true` if `src` can directly read `dst`'s memory.
pub fn can_access(src: &Arc<Device>, dst: &Arc<Device>) -> Result<bool> {
    src.can_access_peer(dst).map_err(Into::into)
}

/// Enable P2P access from `src` to `peer`. Idempotent.
pub fn enable(src: &Arc<Device>, peer: &Arc<Device>) -> Result<()> {
    src.enable_peer_access(peer).map_err(Into::into)
}

/// Enable P2P access in both directions between `a` and `b`.
pub fn enable_bidirectional(a: &Arc<Device>, b: &Arc<Device>) -> Result<()> {
    enable(a, b)?;
    enable(b, a)
}

/// Disable P2P access from `src` to `peer`. Idempotent. Wraps
/// `cuCtxDisablePeerAccess`.
pub fn disable(src: &Arc<Device>, peer: &Arc<Device>) -> Result<()> {
    src.disable_peer_access(peer).map_err(Into::into)
}

/// One P2P link attribute from `src` to `dst`. Wraps `cuDeviceGetP2PAttribute`.
pub fn attribute(src: &Device, dst: &Device, attr: CUdevice_P2PAttribute) -> Result<i32> {
    src.p2p_attribute(dst, attr).map_err(Into::into)
}

/// The directed link `src → dst`, as `cuDeviceGetP2PAttribute` reports it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct P2pLink {
    /// Peer access can be enabled (`ACCESS_SUPPORTED`).
    pub access_supported: bool,
    /// All native atomics work over the link (`NATIVE_ATOMIC_SUPPORTED`).
    pub native_atomics: bool,
    /// Only a subset of native atomics works (`ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED`;
    /// reads `false` on drivers that predate the attribute).
    pub partial_native_atomics: bool,
    /// CUDA arrays are accessible over the link (`CUDA_ARRAY_ACCESS_SUPPORTED`).
    pub cuda_array_access: bool,
    /// Relative link performance; lower is better (`PERFORMANCE_RANK`).
    pub performance_rank: i32,
}

/// Query every attribute of the directed link `src → dst`. `src` and `dst`
/// must be different devices.
pub fn link(src: &Device, dst: &Device) -> Result<P2pLink> {
    use CUdevice_P2PAttribute as A;
    let get = |a| attribute(src, dst, a);
    Ok(P2pLink {
        access_supported: get(A::AccessSupported)? != 0,
        native_atomics: get(A::NativeAtomicSupported)? != 0,
        partial_native_atomics: get(A::OnlyPartialNativeAtomicSupported).unwrap_or(0) != 0,
        cuda_array_access: get(A::CudaArrayAccessSupported)? != 0,
        performance_rank: get(A::PerformanceRank)?,
    })
}

/// `N×N` connectivity matrix.
pub fn topology(devs: &[Arc<Device>]) -> Result<Vec<Vec<bool>>> {
    let n = devs.len();
    let mut m = vec![vec![false; n]; n];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = if i == j {
                true
            } else {
                can_access(&devs[i], &devs[j])?
            };
        }
    }
    Ok(m)
}

/// `N×N` matrix of [`P2pLink`]s; `m[i][j]` describes `devs[i] → devs[j]`.
/// The diagonal is `None`.
pub fn link_topology(devs: &[Arc<Device>]) -> Result<Vec<Vec<Option<P2pLink>>>> {
    let n = devs.len();
    let mut m = vec![vec![None; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                m[i][j] = Some(link(&devs[i], &devs[j])?);
            }
        }
    }
    Ok(m)
}

/// `true` if peer access from `src`'s context to `peer`'s memory is
/// currently enabled (by [`enable`], or by anyone else in the process).
///
/// The driver has no query for this, so it is probed: `cuCtxEnablePeerAccess`
/// either reports `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED`, or succeeds — in
/// which case the access is disabled again at once, leaving the state as it
/// was. A pair that cannot access each other ([`can_access`] is `false`)
/// reads `false` without probing. Not atomic with respect to other threads
/// enabling or disabling the same pair.
pub fn is_enabled(src: &Device, peer: &Device) -> Result<bool> {
    if src.ordinal() == peer.ordinal() || !src.can_access_peer(peer)? {
        return Ok(false);
    }
    src.bind()?;
    let d = src.drv();
    let code = unsafe { (d.cuCtxEnablePeerAccess)(peer.raw_ctx(), 0) };
    if code == CUresult::PeerAccessAlreadyEnabled {
        Ok(true)
    } else if code == CUresult::Success {
        let undo = unsafe { (d.cuCtxDisablePeerAccess)(peer.raw_ctx()) };
        if undo == CUresult::Success {
            Ok(false)
        } else {
            Err(drv::Error::Driver {
                op: "cuCtxDisablePeerAccess",
                code: undo,
            }
            .into())
        }
    } else if code == CUresult::PeerAccessUnsupported {
        Ok(false)
    } else {
        Err(drv::Error::Driver {
            op: "cuCtxEnablePeerAccess",
            code,
        }
        .into())
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Bandwidth probe
// ════════════════════════════════════════════════════════════════════════════

/// Parameters for [`bandwidth`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandwidthOptions {
    /// Size of each copy in bytes. Default 64 MiB.
    pub bytes: usize,
    /// Timed copies per direction. Default 20.
    pub iters: u32,
    /// Untimed copies issued first, per direction. Default 2.
    pub warmup: u32,
    /// Also time both directions at once. Default `false`.
    pub bidirectional: bool,
}

impl Default for BandwidthOptions {
    fn default() -> Self {
        Self {
            bytes: 64 << 20,
            iters: 20,
            warmup: 2,
            bidirectional: false,
        }
    }
}

/// How the driver carried a peer copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CopyPath {
    /// Peer access is enabled between the two contexts, so the driver can
    /// copy directly over PCIe / NVLink.
    Direct,
    /// Peer access is not enabled (or not possible): the driver stages the
    /// copy through host memory.
    Staged,
}

impl fmt::Display for CopyPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Direct => "direct peer copy",
            Self::Staged => "staged through host",
        })
    }
}

/// Result of [`bandwidth`]. Bandwidths are in GB/s (10⁹ bytes per second).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeerBandwidth {
    /// CUDA ordinal of the source device.
    pub src: u32,
    /// CUDA ordinal of the destination device.
    pub dst: u32,
    /// Bytes per copy.
    pub bytes: usize,
    /// Timed copies per direction.
    pub iters: u32,
    /// `cuDeviceCanAccessPeer` is true in at least one direction.
    pub can_access: bool,
    /// Peer access was enabled in at least one direction while timing.
    pub peer_access_enabled: bool,
    /// The path the copies took.
    pub path: CopyPath,
    /// `src → dst` bandwidth, one direction at a time.
    pub gbps: f64,
    /// Mean time per `src → dst` copy, in microseconds.
    pub per_copy_us: f64,
    /// Aggregate bandwidth with `src → dst` and `dst → src` copies running
    /// together (bytes moved in both directions over the elapsed time);
    /// `None` unless [`BandwidthOptions::bidirectional`] was set.
    pub bidirectional_gbps: Option<f64>,
}

impl fmt::Display for PeerBandwidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GPU {} -> GPU {}: {:.2} GB/s ({:.1} us per {} copy, {} iters, {})",
            self.src,
            self.dst,
            self.gbps,
            self.per_copy_us,
            fmt_bytes(self.bytes as u64),
            self.iters,
            self.path
        )?;
        if let Some(bi) = self.bidirectional_gbps {
            write!(f, "; bidirectional {bi:.2} GB/s")?;
        }
        Ok(())
    }
}

fn gbps(bytes: f64, ms: f64) -> f64 {
    if ms > 0.0 {
        bytes / (ms * 1e-3) / 1e9
    } else {
        f64::INFINITY
    }
}

/// Measure peer copy bandwidth from `src` to `dst` with `cuMemcpyPeerAsync`,
/// timed with CUDA events on the destination's stream.
///
/// Works whether or not P2P is available: without peer access the driver
/// stages each copy through host memory, and [`PeerBandwidth::path`] says
/// [`CopyPath::Staged`]. Peer access is not enabled or disabled here — call
/// [`enable_bidirectional`] first to measure the direct path. The buffers are
/// plain `cuMemAlloc` allocations (stream-ordered pool memory is not covered
/// by `cuCtxEnablePeerAccess`) and are freed before returning.
///
/// Fails with [`Error::InvalidArgument`] if `src` and `dst` are the same
/// device or `bytes` / `iters` is zero.
pub fn bandwidth(
    src: &Arc<Device>,
    dst: &Arc<Device>,
    opts: &BandwidthOptions,
) -> Result<PeerBandwidth> {
    if src.ordinal() == dst.ordinal() {
        return Err(Error::InvalidArgument(
            "peer::bandwidth: src and dst must be different devices",
        ));
    }
    if opts.bytes == 0 || opts.iters == 0 {
        return Err(Error::InvalidArgument(
            "peer::bandwidth: bytes and iters must be non-zero",
        ));
    }
    let can = can_access(dst, src)? || can_access(src, dst)?;
    let enabled = is_enabled(dst, src)? || is_enabled(src, dst)?;
    let path = if enabled {
        CopyPath::Direct
    } else {
        CopyPath::Staged
    };

    let src_stream = Stream::new(src.clone())?;
    let dst_stream = Stream::new(dst.clone())?;
    let fwd_src = DeviceBuf::<u8>::alloc_unpooled(src_stream.clone(), opts.bytes)?;
    let mut fwd_dst = DeviceBuf::<u8>::alloc_unpooled(dst_stream.clone(), opts.bytes)?;

    let measured = (|| -> Result<(f64, Option<f64>)> {
        // src → dst, pulled on the destination's stream.
        for _ in 0..opts.warmup {
            fwd_dst.copy_from_peer_async(&fwd_src)?;
        }
        dst_stream.synchronize()?;
        dst.bind()?;
        let timer = Timer::new(&dst_stream)?;
        timer.begin(&dst_stream)?;
        for _ in 0..opts.iters {
            fwd_dst.copy_from_peer_async(&fwd_src)?;
        }
        timer.end(&dst_stream)?;
        let uni_ms = timer.elapsed_ms()? as f64;
        if !opts.bidirectional {
            return Ok((uni_ms, None));
        }

        // Both directions at once: src → dst on dst's stream, dst → src on
        // src's stream, bracketed by events on dst's stream.
        let rev_src = DeviceBuf::<u8>::alloc_unpooled(dst_stream.clone(), opts.bytes)?;
        let mut rev_dst = DeviceBuf::<u8>::alloc_unpooled(src_stream.clone(), opts.bytes)?;
        let bi = (|| -> Result<f64> {
            for _ in 0..opts.warmup {
                fwd_dst.copy_from_peer_async(&fwd_src)?;
                rev_dst.copy_from_peer_async(&rev_src)?;
            }
            dst_stream.synchronize()?;
            src_stream.synchronize()?;
            src.bind()?;
            let rev_done = Event::new(src.clone())?;
            dst.bind()?;
            let start = TimingEvent::new(dst.clone())?;
            let stop = TimingEvent::new(dst.clone())?;
            start.record(&dst_stream)?;
            src_stream.wait_for(start.as_event())?;
            for _ in 0..opts.iters {
                fwd_dst.copy_from_peer_async(&fwd_src)?;
                rev_dst.copy_from_peer_async(&rev_src)?;
            }
            rev_done.record(&src_stream)?;
            dst_stream.wait_for(&rev_done)?;
            stop.record(&dst_stream)?;
            stop.synchronize()?;
            Ok(TimingEvent::elapsed_ms(&start, &stop)? as f64)
        })();
        let _ = src_stream.synchronize();
        let _ = dst_stream.synchronize();
        src.bind()?;
        drop(rev_dst);
        dst.bind()?;
        drop(rev_src);
        Ok((uni_ms, Some(bi?)))
    })();

    // Free each buffer with its own context current.
    let _ = src_stream.synchronize();
    let _ = dst_stream.synchronize();
    src.bind()?;
    drop(fwd_src);
    dst.bind()?;
    drop(fwd_dst);
    let (uni_ms, bi_ms) = measured?;

    let total = opts.bytes as f64 * opts.iters as f64;
    Ok(PeerBandwidth {
        src: src.ordinal(),
        dst: dst.ordinal(),
        bytes: opts.bytes,
        iters: opts.iters,
        can_access: can,
        peer_access_enabled: enabled,
        path,
        gbps: gbps(total, uni_ms),
        per_copy_us: uni_ms * 1e3 / opts.iters as f64,
        bidirectional_gbps: bi_ms.map(|ms| gbps(2.0 * total, ms)),
    })
}

// ════════════════════════════════════════════════════════════════════════════
// Readiness report
// ════════════════════════════════════════════════════════════════════════════

/// Driver registry keys (`NVreg_RegistryDwords`) that affect P2P or BAR1.
/// [`P2pReport::p2p_registry_overrides`] picks these out of the driver's
/// active settings.
pub const P2P_REGISTRY_KEYS: [&str; 6] = [
    "RMDisableFeatureDisablement",
    "EnableResizableBar",
    "ForceP2P",
    "RMForceP2PType",
    "RMPcieP2PType",
    "RMDynBar1P2PEnable",
];

/// One device in a [`P2pReport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceP2p {
    /// CUDA ordinal.
    pub ordinal: u32,
    /// Product name (`cuDeviceGetName`).
    pub name: String,
    /// PCI bus id (`cuDeviceGetPCIBusId`), e.g. `"0000:01:00.0"`.
    pub pci_bus_id: Option<String>,
    /// Framebuffer size in bytes (`cuDeviceTotalMem`).
    pub framebuffer_bytes: u64,
    /// BAR1 aperture size in bytes (NVML `bar1_memory`); `None` without NVML.
    pub bar1_bytes: Option<u64>,
    /// `true` when BAR1 is at least as large as the framebuffer, as it is
    /// with Resizable BAR; `None` without NVML.
    pub bar1_covers_framebuffer: Option<bool>,
}

/// One ordered pair `src → dst` in a [`P2pReport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairP2p {
    /// CUDA ordinal of the source device.
    pub src: u32,
    /// CUDA ordinal of the destination device.
    pub dst: u32,
    /// The CUDA view of the link (`cuDeviceGetP2PAttribute`).
    pub link: P2pLink,
    /// NVML P2P read status (`nvmlDeviceGetP2PStatus`); `None` without NVML.
    pub nvml_read: Option<P2pStatus>,
    /// NVML P2P write status; `None` without NVML.
    pub nvml_write: Option<P2pStatus>,
    /// NVML P2P atomics status; `None` without NVML.
    pub nvml_atomics: Option<P2pStatus>,
    /// Closest common ancestor on the PCIe/NUMA path
    /// (`nvmlDeviceGetTopologyCommonAncestor`); `None` without NVML and on
    /// every OS but Linux, where NVML does not offer it.
    pub topology: Option<TopologyLevel>,
}

/// How much a [`P2pFinding`] matters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
    /// Context worth knowing; nothing is wrong.
    Info,
    /// Something limits or blocks P2P.
    Warning,
}

/// A diagnostic in a [`P2pReport`]. `Display` gives a readable explanation
/// with the remedy.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum P2pFinding {
    /// Peer access between `a` and `b` is unavailable in at least one
    /// direction.
    PeerAccessBlocked {
        /// CUDA ordinal of one device.
        a: u32,
        /// CUDA ordinal of the other.
        b: u32,
        /// The first non-OK NVML read / write status between them, if NVML
        /// gave one.
        nvml_status: Option<P2pStatus>,
        /// Either device is a GeForce board, whose P2P the stock driver
        /// disables by product policy.
        geforce: bool,
    },
    /// BAR1 is smaller than the framebuffer on a multi-GPU host.
    Bar1SmallerThanFramebuffer {
        /// CUDA ordinal.
        ordinal: u32,
        /// BAR1 size in bytes.
        bar1_bytes: u64,
        /// Framebuffer size in bytes.
        framebuffer_bytes: u64,
        /// The device has at least one peer it can access.
        p2p_enabled: bool,
        /// The driver was loaded with `EnableResizableBar` set.
        rebar_requested: bool,
    },
    /// The path between two P2P-capable devices crosses the CPU (NVML level
    /// `NODE` or `SYSTEM`), which NCCL does not use for P2P by default.
    PathCrossesCpu {
        /// CUDA ordinal of one device.
        a: u32,
        /// CUDA ordinal of the other.
        b: u32,
        /// The NVML topology level.
        level: TopologyLevel,
    },
    /// The IOMMU translates GPU DMA (Linux).
    IommuTranslated {
        /// What showed it.
        evidence: String,
    },
    /// The NVIDIA kernel module was loaded with registry overrides that
    /// affect P2P or BAR1 (Linux).
    DriverRegistryOverrides {
        /// The overriding `key=value` pairs, from [`P2P_REGISTRY_KEYS`].
        keys: Vec<(String, String)>,
    },
}

impl P2pFinding {
    /// How much the finding matters.
    pub fn severity(&self) -> Severity {
        match self {
            Self::DriverRegistryOverrides { .. } => Severity::Info,
            _ => Severity::Warning,
        }
    }
}

const REBAR_HINT: &str = "enable Resizable BAR and Above 4G Decoding in the UEFI setup";

impl fmt::Display for P2pFinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PeerAccessBlocked {
                a,
                b,
                nvml_status,
                geforce,
            } => {
                write!(f, "GPU {a} <-> GPU {b}: peer access is unavailable")?;
                if let Some(s) = nvml_status {
                    write!(f, " (NVML: {})", status_name(*s))?;
                }
                f.write_str(". ")?;
                if *geforce {
                    f.write_str(
                        "The stock driver disables P2P on GeForce boards. Known ways to \
                         enable it: a kernel driver that enables BAR1 P2P (e.g. the QuixiAI \
                         or tinygrad open-gpu-kernel-modules forks), or the stock driver \
                         loaded with the registry keys \
                         RMDisableFeatureDisablement=1;EnableResizableBar=1 (undocumented \
                         GSP firmware keys; may destabilise the GPU). Both need Resizable \
                         BAR and apply to the Linux kernel driver. Peer copies still work, \
                         staged through host memory.",
                    )
                } else {
                    let why = match nvml_status {
                        Some(s) if *s == P2pStatus::ChipsetNotSupported => {
                            "The chipset does not support P2P between these GPUs. "
                        }
                        Some(s) if *s == P2pStatus::GpuNotSupported => {
                            "The driver does not support P2P on this GPU. "
                        }
                        Some(s) if *s == P2pStatus::IohTopologyNotSupported => {
                            "The I/O hub topology between these GPUs does not support P2P. "
                        }
                        Some(s) if *s == P2pStatus::DisabledByRegkey => {
                            "P2P is disabled by a driver registry key. "
                        }
                        _ => "",
                    };
                    write!(
                        f,
                        "{why}Peer copies still work, staged through host memory."
                    )
                }
            }
            Self::Bar1SmallerThanFramebuffer {
                ordinal,
                bar1_bytes,
                framebuffer_bytes,
                p2p_enabled,
                rebar_requested,
            } => {
                write!(
                    f,
                    "GPU {ordinal}: BAR1 is {} but the framebuffer is {}. ",
                    fmt_bytes(*bar1_bytes),
                    fmt_bytes(*framebuffer_bytes)
                )?;
                if *p2p_enabled {
                    write!(
                        f,
                        "Peer copies will work, but persistent peer mappings (e.g. NCCL) \
                         will not fit; {REBAR_HINT}."
                    )
                } else if *rebar_requested {
                    f.write_str(
                        "The driver was loaded with EnableResizableBar=1, but BAR1 has not \
                         grown: Resizable BAR / Above 4G Decoding must also be enabled in \
                         the UEFI setup.",
                    )
                } else {
                    write!(
                        f,
                        "Enabling P2P on this board needs BAR1 to cover the framebuffer; \
                         {REBAR_HINT}."
                    )
                }
            }
            Self::PathCrossesCpu { a, b, level } => write!(
                f,
                "GPU {a} <-> GPU {b}: the path crosses the CPU ({}). NCCL uses P2P only \
                 for GPUs under a common PCIe switch by default and will fall back to \
                 shared memory here; set NCCL_P2P_LEVEL=SYS to let it use P2P.",
                topology_name(*level)
            ),
            Self::IommuTranslated { evidence } => write!(
                f,
                "The IOMMU translates GPU DMA ({evidence}); peer copies can drop to about \
                 1 GB/s. Boot with iommu=pt (passthrough) to restore full peer bandwidth."
            ),
            Self::DriverRegistryOverrides { keys } => {
                f.write_str(
                    "The NVIDIA kernel module was loaded with P2P-related registry overrides: ",
                )?;
                for (i, (k, v)) in keys.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{k}={v}")?;
                }
                f.write_str(".")
            }
        }
    }
}

/// Everything [`readiness`] found, as plain data. `Display` prints it as a
/// table followed by the findings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct P2pReport {
    /// NVML loaded and initialised; when `false` every NVML-sourced field is
    /// `None`.
    pub nvml_available: bool,
    /// One entry per device, in the order given.
    pub devices: Vec<DeviceP2p>,
    /// Every ordered pair of distinct devices.
    pub pairs: Vec<PairP2p>,
    /// The NVIDIA kernel module's active `NVreg_RegistryDwords`, as
    /// `key=value` pairs (Linux; `None` when unreadable or on other OSes).
    pub driver_registry: Option<Vec<(String, String)>>,
    /// Diagnostics, warnings first.
    pub issues: Vec<P2pFinding>,
}

impl P2pReport {
    /// The diagnostics, warnings first.
    pub fn findings(&self) -> &[P2pFinding] {
        &self.issues
    }

    /// `true` if any finding is a [`Severity::Warning`].
    pub fn has_warnings(&self) -> bool {
        self.issues
            .iter()
            .any(|f| f.severity() == Severity::Warning)
    }

    /// The ordered pair `src → dst`, by CUDA ordinal.
    pub fn pair(&self, src: u32, dst: u32) -> Option<&PairP2p> {
        self.pairs.iter().find(|p| p.src == src && p.dst == dst)
    }

    /// The device with CUDA ordinal `ordinal`.
    pub fn device(&self, ordinal: u32) -> Option<&DeviceP2p> {
        self.devices.iter().find(|d| d.ordinal == ordinal)
    }

    /// The entries of [`P2pReport::driver_registry`] whose key is one of
    /// [`P2P_REGISTRY_KEYS`] (compared case-insensitively).
    pub fn p2p_registry_overrides(&self) -> Vec<(&str, &str)> {
        p2p_overrides(self.driver_registry.as_deref().unwrap_or(&[]))
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect()
    }
}

fn p2p_overrides(reg: &[(String, String)]) -> impl Iterator<Item = &(String, String)> {
    reg.iter().filter(|(k, _)| {
        P2P_REGISTRY_KEYS
            .iter()
            .any(|known| known.eq_ignore_ascii_case(k))
    })
}

fn registry_flag(reg: &[(String, String)], key: &str) -> bool {
    reg.iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case(key))
        .any(|(_, v)| parse_dword(v).is_some_and(|n| n != 0))
}

fn parse_dword(v: &str) -> Option<u32> {
    let v = v.trim();
    match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => v.parse().ok(),
    }
}

/// The `nvidia-smi topo -m` spelling of an NVML topology level: `PIX`, `PXB`,
/// `PHB`, `NODE`, `SYS` (and `internal` for a multi-GPU board).
pub fn topology_name(level: TopologyLevel) -> &'static str {
    match level {
        TopologyLevel::Internal => "internal",
        TopologyLevel::Single => "PIX",
        TopologyLevel::Multiple => "PXB",
        TopologyLevel::HostBridge => "PHB",
        TopologyLevel::Node => "NODE",
        TopologyLevel::System => "SYS",
        _ => "unknown",
    }
}

fn status_name(s: P2pStatus) -> &'static str {
    s.name().unwrap_or("unknown")
}

fn fmt_bytes(b: u64) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    const MIB: f64 = (1u64 << 20) as f64;
    let f = b as f64;
    if f >= GIB {
        format!("{:.2} GiB", f / GIB)
    } else {
        format!("{:.0} MiB", f / MIB)
    }
}

fn yes_no(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "no"
    }
}

impl fmt::Display for P2pReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "P2P readiness: {} device(s), NVML {}",
            self.devices.len(),
            if self.nvml_available {
                "available"
            } else {
                "unavailable"
            }
        )?;
        writeln!(
            f,
            "{:>4}  {:<30} {:<14} {:>12} {:>12}  BAR1>=FB",
            "dev", "name", "pci", "framebuffer", "BAR1"
        )?;
        for d in &self.devices {
            writeln!(
                f,
                "{:>4}  {:<30} {:<14} {:>12} {:>12}  {}",
                d.ordinal,
                d.name,
                d.pci_bus_id.as_deref().unwrap_or("-"),
                fmt_bytes(d.framebuffer_bytes),
                d.bar1_bytes.map_or_else(|| "-".into(), fmt_bytes),
                d.bar1_covers_framebuffer.map_or("-", yes_no),
            )?;
        }
        if !self.pairs.is_empty() {
            writeln!(
                f,
                "{:>6}  {:<6} {:<7} {:>4}  {:<20} {:<20} {:<20} topology",
                "pair", "access", "atomics", "rank", "nvml read", "nvml write", "nvml atomics"
            )?;
            let st = |s: Option<P2pStatus>| s.map_or("-", status_name);
            for p in &self.pairs {
                writeln!(
                    f,
                    "{:>6}  {:<6} {:<7} {:>4}  {:<20} {:<20} {:<20} {}",
                    format!("{}->{}", p.src, p.dst),
                    yes_no(p.link.access_supported),
                    yes_no(p.link.native_atomics),
                    p.link.performance_rank,
                    st(p.nvml_read),
                    st(p.nvml_write),
                    st(p.nvml_atomics),
                    p.topology.map_or("-", topology_name),
                )?;
            }
        }
        if let Some(reg) = &self.driver_registry {
            if reg.is_empty() {
                writeln!(f, "driver registry: (none)")?;
            } else {
                let joined: Vec<String> = reg.iter().map(|(k, v)| format!("{k}={v}")).collect();
                writeln!(f, "driver registry: {}", joined.join(";"))?;
            }
        }
        if self.issues.is_empty() {
            write!(f, "findings: none")
        } else {
            write!(f, "findings:")?;
            for i in &self.issues {
                let tag = match i.severity() {
                    Severity::Warning => "warn",
                    Severity::Info => "info",
                };
                write!(f, "\n  [{tag}] {i}")?;
            }
            Ok(())
        }
    }
}

/// Inspect `devs` and report how ready they are for peer-to-peer traffic.
///
/// Per device: framebuffer size (CUDA) and BAR1 size (NVML). Per ordered
/// pair: the CUDA [`P2pLink`], the NVML P2P read / write / atomics status,
/// and the NVML topology level (Linux only). On Linux it also reads, without
/// changing anything, the IOMMU state of each GPU
/// (`/sys/bus/pci/devices/<bdf>/iommu_group/type`, falling back to
/// `/sys/class/iommu` and `/proc/cmdline`) and the NVIDIA kernel module's
/// registry settings (`/proc/driver/nvidia/params`, falling back to
/// `/sys/module/nvidia/parameters/NVreg_RegistryDwords`); unreadable files
/// are skipped.
///
/// The findings cover P2P blocked by the driver, BAR1 too small for
/// persistent peer mappings, pairs whose path crosses the CPU (where NCCL
/// needs `NCCL_P2P_LEVEL=SYS`), translated-mode IOMMU, and P2P-related
/// registry overrides. A kernel driver that enables BAR1 P2P on GeForce is
/// picked up automatically: its pairs simply report access.
///
/// Without NVML the NVML fields are `None` and the report is still produced.
/// Errors only when a CUDA query fails. Nothing is changed: no peer access
/// is enabled, no environment variable or driver setting is written.
pub fn readiness(devs: &[Arc<Device>]) -> Result<P2pReport> {
    let nvml_available = crate::nvml::Nvml::init().is_ok();
    let nvml: Vec<Option<NvmlDevice>> = devs
        .iter()
        .map(|d| {
            if nvml_available {
                NvmlDevice::from_cuda(d).ok()
            } else {
                None
            }
        })
        .collect();

    let mut devices = Vec::with_capacity(devs.len());
    for (d, n) in devs.iter().zip(&nvml) {
        let framebuffer_bytes = d.total_mem()? as u64;
        let bar1_bytes = n
            .as_ref()
            .and_then(|n| n.bar1_memory().ok())
            .map(|b| b.total);
        devices.push(DeviceP2p {
            ordinal: d.ordinal(),
            name: d.name()?,
            pci_bus_id: d.pci_bus_id().ok(),
            framebuffer_bytes,
            bar1_bytes,
            bar1_covers_framebuffer: bar1_bytes.map(|b| b >= framebuffer_bytes),
        });
    }

    let mut pairs = Vec::new();
    for (i, a) in devs.iter().enumerate() {
        for (j, b) in devs.iter().enumerate() {
            if i == j || a.ordinal() == b.ordinal() {
                continue;
            }
            let both = nvml[i].as_ref().zip(nvml[j].as_ref());
            let status = |cap| both.and_then(|(x, y)| x.p2p_status(y, cap).ok());
            pairs.push(PairP2p {
                src: a.ordinal(),
                dst: b.ordinal(),
                link: link(a, b)?,
                nvml_read: status(P2pCap::Read),
                nvml_write: status(P2pCap::Write),
                nvml_atomics: status(P2pCap::Atomics),
                topology: both.and_then(|(x, y)| x.topology_common_ancestor(y).ok()),
            });
        }
    }

    let driver_registry = read_driver_registry();
    let issues = diagnose(
        &devices,
        &pairs,
        driver_registry.as_deref(),
        iommu_evidence(&devices),
    );
    Ok(P2pReport {
        nvml_available,
        devices,
        pairs,
        driver_registry,
        issues,
    })
}

/// Derive the findings from the gathered data. Pure, so it is unit-tested.
fn diagnose(
    devices: &[DeviceP2p],
    pairs: &[PairP2p],
    registry: Option<&[(String, String)]>,
    iommu: Option<String>,
) -> Vec<P2pFinding> {
    let mut out = Vec::new();
    let pair = |s: u32, d: u32| pairs.iter().find(|p| p.src == s && p.dst == d);
    let is_geforce = |o: u32| {
        devices
            .iter()
            .any(|d| d.ordinal == o && d.name.contains("GeForce"))
    };

    for (i, a) in devices.iter().enumerate() {
        for b in &devices[i + 1..] {
            let (Some(ab), Some(ba)) = (pair(a.ordinal, b.ordinal), pair(b.ordinal, a.ordinal))
            else {
                continue;
            };
            if ab.link.access_supported && ba.link.access_supported {
                if let Some(level) = ab.topology.or(ba.topology) {
                    if level == TopologyLevel::Node || level == TopologyLevel::System {
                        out.push(P2pFinding::PathCrossesCpu {
                            a: a.ordinal,
                            b: b.ordinal,
                            level,
                        });
                    }
                }
                continue;
            }
            let nvml_status = [ab.nvml_read, ba.nvml_read, ab.nvml_write, ba.nvml_write]
                .into_iter()
                .flatten()
                .find(|s| *s != P2pStatus::Ok);
            out.push(P2pFinding::PeerAccessBlocked {
                a: a.ordinal,
                b: b.ordinal,
                nvml_status,
                geforce: is_geforce(a.ordinal) || is_geforce(b.ordinal),
            });
        }
    }

    let rebar_requested = registry.is_some_and(|r| registry_flag(r, "EnableResizableBar"));
    if devices.len() >= 2 {
        for d in devices {
            let Some(bar1) = d.bar1_bytes else { continue };
            if bar1 >= d.framebuffer_bytes {
                continue;
            }
            let p2p_enabled = pairs
                .iter()
                .any(|p| (p.src == d.ordinal || p.dst == d.ordinal) && p.link.access_supported);
            out.push(P2pFinding::Bar1SmallerThanFramebuffer {
                ordinal: d.ordinal,
                bar1_bytes: bar1,
                framebuffer_bytes: d.framebuffer_bytes,
                p2p_enabled,
                rebar_requested,
            });
        }
        if let Some(evidence) = iommu {
            out.push(P2pFinding::IommuTranslated { evidence });
        }
    }

    if let Some(reg) = registry {
        let keys: Vec<(String, String)> = p2p_overrides(reg).cloned().collect();
        if !keys.is_empty() {
            out.push(P2pFinding::DriverRegistryOverrides { keys });
        }
    }

    out.sort_by_key(|f| std::cmp::Reverse(f.severity()));
    out
}

// ── Host-side probes (Linux) ────────────────────────────────────────────────

/// Parse an `NVreg_RegistryDwords` string — `"key=value;key=value"`,
/// optionally quoted, `(null)` when unset — into `(key, value)` pairs.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_registry_dwords(s: &str) -> Vec<(String, String)> {
    let s = s.trim().trim_matches('"').trim();
    if s.is_empty() || s == "(null)" {
        return Vec::new();
    }
    s.split(';')
        .map(str::trim)
        .filter(|e| !e.is_empty())
        .map(|e| match e.split_once('=') {
            Some((k, v)) => (k.trim().to_string(), v.trim().to_string()),
            None => (e.to_string(), String::new()),
        })
        .collect()
}

/// The value of the `RegistryDwords:` line of `/proc/driver/nvidia/params`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn registry_dwords_from_params(params: &str) -> Option<&str> {
    params.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        (k.trim() == "RegistryDwords").then(|| v.trim())
    })
}

/// `true` if the kernel command line puts the IOMMU in passthrough or turns
/// it off.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn cmdline_disables_iommu_translation(cmdline: &str) -> bool {
    cmdline.split_whitespace().any(|t| {
        matches!(
            t,
            "iommu=pt"
                | "iommu=off"
                | "intel_iommu=off"
                | "amd_iommu=off"
                | "iommu.passthrough=1"
                | "iommu.passthrough=on"
                | "iommu.passthrough=y"
        )
    })
}

/// `true` for an IOMMU group `type` that translates DMA (`DMA`, `DMA-FQ`);
/// `identity` is passthrough.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn iommu_group_type_is_translated(ty: &str) -> bool {
    ty.trim().starts_with("DMA")
}

#[cfg(target_os = "linux")]
fn read_driver_registry() -> Option<Vec<(String, String)>> {
    if let Ok(params) = std::fs::read_to_string("/proc/driver/nvidia/params") {
        if let Some(v) = registry_dwords_from_params(&params) {
            return Some(parse_registry_dwords(v));
        }
    }
    std::fs::read_to_string("/sys/module/nvidia/parameters/NVreg_RegistryDwords")
        .ok()
        .map(|v| parse_registry_dwords(&v))
}

#[cfg(not(target_os = "linux"))]
fn read_driver_registry() -> Option<Vec<(String, String)>> {
    None
}

#[cfg(target_os = "linux")]
fn iommu_evidence(devices: &[DeviceP2p]) -> Option<String> {
    // The per-GPU IOMMU group type is authoritative when readable.
    let mut known = false;
    let mut translated = Vec::new();
    for d in devices {
        let Some(bdf) = &d.pci_bus_id else { continue };
        let path = format!(
            "/sys/bus/pci/devices/{}/iommu_group/type",
            bdf.to_ascii_lowercase()
        );
        if let Ok(ty) = std::fs::read_to_string(&path) {
            known = true;
            if iommu_group_type_is_translated(&ty) {
                translated.push(format!("GPU {} IOMMU group type {}", d.ordinal, ty.trim()));
            }
        }
    }
    if known {
        return (!translated.is_empty()).then(|| translated.join(", "));
    }
    let has_iommu = std::fs::read_dir("/sys/class/iommu")
        .map(|mut it| it.next().is_some())
        .unwrap_or(false);
    if !has_iommu {
        return None;
    }
    let cmdline = std::fs::read_to_string("/proc/cmdline").ok()?;
    (!cmdline_disables_iommu_translation(&cmdline)).then(|| {
        "/sys/class/iommu has entries and /proc/cmdline sets neither iommu=pt nor iommu=off"
            .to_string()
    })
}

#[cfg(not(target_os = "linux"))]
fn iommu_evidence(_devices: &[DeviceP2p]) -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv(k: &str, v: &str) -> (String, String) {
        (k.to_string(), v.to_string())
    }

    #[test]
    fn registry_parser() {
        assert_eq!(
            parse_registry_dwords("\"RMDisableFeatureDisablement=1;EnableResizableBar=1\"\n"),
            vec![
                kv("RMDisableFeatureDisablement", "1"),
                kv("EnableResizableBar", "1")
            ]
        );
        assert_eq!(
            parse_registry_dwords(" ForceP2P = 0x11 ; ;RMPcieP2PType=2;Bare"),
            vec![
                kv("ForceP2P", "0x11"),
                kv("RMPcieP2PType", "2"),
                kv("Bare", "")
            ]
        );
        assert!(parse_registry_dwords("(null)\n").is_empty());
        assert!(parse_registry_dwords("\"\"").is_empty());
        assert!(parse_registry_dwords("").is_empty());

        let params = "ResmanDebugLevel: 4294967295\nRegistryDwords: \"EnableResizableBar=1\"\n\
                      RegistryDwordsPerDevice: \"\"\n";
        assert_eq!(
            registry_dwords_from_params(params),
            Some("\"EnableResizableBar=1\"")
        );
        assert_eq!(registry_dwords_from_params("Foo: 1\n"), None);

        let reg = vec![kv("enableresizablebar", "0x1"), kv("Unrelated", "1")];
        assert!(registry_flag(&reg, "EnableResizableBar"));
        assert!(!registry_flag(
            &[kv("EnableResizableBar", "0")],
            "EnableResizableBar"
        ));
        assert_eq!(p2p_overrides(&reg).count(), 1);
    }

    #[test]
    fn iommu_parsers() {
        assert!(cmdline_disables_iommu_translation(
            "BOOT_IMAGE=/vmlinuz root=/dev/sda1 amd_iommu=on iommu=pt quiet"
        ));
        assert!(cmdline_disables_iommu_translation("intel_iommu=off"));
        assert!(!cmdline_disables_iommu_translation("intel_iommu=on quiet"));
        assert!(!cmdline_disables_iommu_translation("xiommu=ptx"));
        assert!(iommu_group_type_is_translated("DMA-FQ\n"));
        assert!(iommu_group_type_is_translated("DMA"));
        assert!(!iommu_group_type_is_translated("identity\n"));
    }

    fn dev(o: u32, name: &str, fb: u64, bar1: Option<u64>) -> DeviceP2p {
        DeviceP2p {
            ordinal: o,
            name: name.into(),
            pci_bus_id: None,
            framebuffer_bytes: fb,
            bar1_bytes: bar1,
            bar1_covers_framebuffer: bar1.map(|b| b >= fb),
        }
    }

    fn pair(
        s: u32,
        d: u32,
        access: bool,
        st: Option<P2pStatus>,
        t: Option<TopologyLevel>,
    ) -> PairP2p {
        PairP2p {
            src: s,
            dst: d,
            link: P2pLink {
                access_supported: access,
                ..Default::default()
            },
            nvml_read: st,
            nvml_write: st,
            nvml_atomics: st,
            topology: t,
        }
    }

    #[test]
    fn diagnose_blocked_geforce_with_small_bar1() {
        let fb = 24 << 30;
        let devices = [
            dev(0, "NVIDIA GeForce RTX 3090 Ti", fb, Some(256 << 20)),
            dev(1, "NVIDIA GeForce RTX 3090 Ti", fb, Some(256 << 20)),
        ];
        let st = Some(P2pStatus::GpuNotSupported);
        let pairs = [pair(0, 1, false, st, None), pair(1, 0, false, st, None)];
        let reg = vec![kv("EnableResizableBar", "1")];
        let f = diagnose(&devices, &pairs, Some(&reg), None);
        assert!(matches!(
            f[0],
            P2pFinding::PeerAccessBlocked {
                a: 0,
                b: 1,
                geforce: true,
                ..
            }
        ));
        let text = f[0].to_string();
        assert!(text.contains("RMDisableFeatureDisablement=1;EnableResizableBar=1"));
        assert!(text.contains("open-gpu-kernel-modules"));
        let bar1: Vec<_> = f
            .iter()
            .filter(|x| {
                matches!(
                    x,
                    P2pFinding::Bar1SmallerThanFramebuffer {
                        rebar_requested: true,
                        ..
                    }
                )
            })
            .collect();
        assert_eq!(bar1.len(), 2);
        assert!(bar1[0].to_string().contains("UEFI"));
        assert!(matches!(
            f.last(),
            Some(P2pFinding::DriverRegistryOverrides { .. })
        ));
    }

    #[test]
    fn diagnose_p2p_across_cpu_and_iommu() {
        let fb = 24 << 30;
        let devices = [
            dev(0, "NVIDIA A100", fb, Some(32 << 30)),
            dev(1, "NVIDIA A100", fb, Some(32 << 30)),
        ];
        let ok = Some(P2pStatus::Ok);
        let sys = Some(TopologyLevel::System);
        let pairs = [pair(0, 1, true, ok, sys), pair(1, 0, true, ok, sys)];
        let f = diagnose(&devices, &pairs, None, Some("test".into()));
        assert_eq!(f.len(), 2);
        assert!(f
            .iter()
            .any(|x| x.to_string().contains("NCCL_P2P_LEVEL=SYS")));
        assert!(f.iter().any(|x| x.to_string().contains("iommu=pt")));

        // The same pair under one PCIe switch: nothing to report.
        let pix = Some(TopologyLevel::Single);
        let pairs = [pair(0, 1, true, ok, pix), pair(1, 0, true, ok, pix)];
        assert!(diagnose(&devices, &pairs, None, None).is_empty());

        // P2P enabled but BAR1 still 256 MiB: persistent mappings won't fit.
        let small = [
            dev(0, "NVIDIA GeForce RTX 4090", fb, Some(256 << 20)),
            dev(1, "NVIDIA GeForce RTX 4090", fb, Some(256 << 20)),
        ];
        let f = diagnose(&small, &pairs, None, None);
        assert_eq!(f.len(), 2);
        assert!(f[0].to_string().contains("persistent peer mappings"));
    }

    #[test]
    fn diagnose_single_device_is_quiet() {
        let devices = [dev(
            0,
            "NVIDIA GeForce RTX 3090 Ti",
            24 << 30,
            Some(256 << 20),
        )];
        assert!(diagnose(&devices, &[], None, Some("x".into())).is_empty());
    }
}
