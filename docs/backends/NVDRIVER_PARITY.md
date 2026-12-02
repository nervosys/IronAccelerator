# Capability map: `nvdriver` → IronAccelerator

[`nvdriver`](https://github.com/QuixiAI/nvdriver) is a Rust **Linux kernel
driver** (`nvidia_rs.ko`) that replaces NVIDIA's kernel module. IronAccelerator
is a **userspace** driver layer that loads NVIDIA's own libraries on top of
whatever kernel driver is installed — stock, open, or `nvdriver`. The two sit
at different layers, so "parity" here means: everything `nvdriver` makes
available to applications, IronAccelerator exposes as a typed Rust API, on
Linux and Windows.

Status key: **✓** exposed and live-tested · **✓ (platform)** exposed; the
driver reports it unsupported on the test machine (Windows 11, 2× RTX 3090 Ti)
· **—** kernel-only, out of scope (see below).

## What applications get

| `nvdriver` capability | IronAccelerator | Status |
|---|---|---|
| CUDA driver API, cuBLAS / cuBLASLt / cuDNN / cuFFT / cuRAND / cuSPARSE / cuSOLVER / NCCL / NVRTC, VMM, graphs, streams, events, multi-context | `drv`, `blas`, `cudnn`, `fft`, `rng`, `cusparse`, `cusolver`, `cutensor`, `nccl`, `kernel`, `advanced`, `graph` | ✓ |
| PCIe / NVLink P2P | `peer::link_topology` (access, native atomics, perf rank via `cuDeviceGetP2PAttribute`), `peer::enable` / `disable`, NVML `p2p_status` per capability | ✓ (GeForce P2P is disabled by the stock driver) |
| P2P readiness diagnostics (BAR1 vs framebuffer, driver P2P policy, PCIe / NUMA path, IOMMU mode, P2P registry keys) | `peer::readiness` → `P2pReport` with typed `P2pFinding`s: P2P blocked by the driver, BAR1 too small for persistent peer mappings (NCCL), pairs crossing the CPU (`NCCL_P2P_LEVEL=SYS`), translated-mode IOMMU (`iommu=pt`), active `NVreg_RegistryDwords` P2P keys. NVML topology via `NvmlDevice::topology_common_ancestor`. Report only; changes nothing. | Validated for blocked peer access and BAR1 on Windows and WSL2. Native Linux topology, IOMMU and registry queries remain unverified. |
| Peer copy bandwidth | `peer::bandwidth` — timed `cuMemcpyPeerAsync`, unidirectional and bidirectional, reporting whether the copy went direct or was staged through host | Validated for host-staged copies. Direct copies remain unverified. |
| GPUDirect RDMA / `nvidia-peermem` | `interop`: exportable VMM allocations with `gpu_direct_rdma_capable`, pointer attributes + `SYNC_MEMOPS`, `flush_gpu_direct_rdma_writes`, RDMA device-attribute probe | ✓ (platform) |
| `dma-buf` / P2PDMA export | `interop::dma_buf_fd` (`cuMemGetHandleForAddressRange`) | ✓ (platform: Linux only) |
| CUDA IPC, multi-process | `interop`: IPC memory and event handles; POSIX-fd / Win32 NT / fabric shareable handles with import / retain | ✓ |
| UVM / managed memory, HMM, prefetch | `managed::ManagedBuf`: alloc, host access, `advise`, `prefetch_to`, range attributes | ✓ (advise / prefetch: platform — needs concurrent managed access) |
| Persisting L2 (`EVICT_LAST`) | `Device::set_limit(PersistingL2CacheSize)`, `reset_persisting_l2_cache`, `Stream::set_access_policy_window` | ✓ |
| NVLink multicast (NVLS) | `advanced::MulticastTeam` | ✓ (platform: needs NVSwitch) |
| SM partitioning | `advanced::GreenContext` | ✓ |
| `nvidia-smi` / NVML / hwmon telemetry: temperature, power, energy, clocks, utilization, memory, BAR1, fan, P-state, throttle reasons, PCIe link / throughput, ECC, NVLink, VBIOS, processes | `nvml::NvmlDevice` getters; `NvmlDevice::from_cuda` | ✓ |
| Runtime clock tuning, power limit, ECC toggle | `nvml::NvmlDevice::set_locked_clocks` / `set_locked_memory_clocks` / `set_application_clocks` / `set_power_limit_mw` / `set_ecc_mode` / `set_compute_mode` / `set_persistence_mode` (+ resets). Within the vendor's limits; needs root / admin. | ✓ (returns NoPermission unprivileged) |
| MIG | `nvml::NvmlDevice::mig_mode` | ✓ (platform: A100 / H100 class) |
| Unprivileged profiling (CUPTI, `ncu`, `nsys`) | `cupti`, `profile`, `observe` (NVTX). Whether counters are open to non-root users is the kernel driver's setting. | ✓ |
| NVENC / NVDEC | `nvenc::Encoder`, `nvdec::{DecoderCaps, Decoder, VideoParser}` — caps, encode from device memory, parse + decode + map frames | ✓ (H.264 / HEVC encode, H.264 / HEVC / AV1 decode on 3090 Ti) |
| Fault reporting (`CUDA_ERROR_ILLEGAL_ADDRESS` = 700 etc.) | Every status is a lossless `u32` newtype; unknown codes keep their value | ✓ |

IronAccelerator goes beyond `nvdriver`'s scope in being cross-vendor (ROCm,
Vulkan, D3D12, Metal, Level Zero, OpenGL, …) behind one `ComputeDevice` trait,
and in running on Windows.

## Peer diagnostics validation

All six `peer_diag` tests ran on Debian WSL2 with two RTX 3090 Ti GPUs. CUDA
reported peer access unavailable in both directions. Each GPU reported
256 MiB of BAR1. Host-staged bandwidth measured 3.92 GB/s from GPU 0 to GPU 1
and 5.14 GB/s in reverse. NVML returned `Not Supported` for topology, and
the guest exposed no IOMMU groups. A native Linux host with a peer-capable
GPU pair is still needed for direct copies and live topology, IOMMU and
registry validation.

```sh
cargo test --locked -p ironaccelerator-cuda --test peer_diag -- --nocapture
```

## Out of scope: kernel-driver work

These live inside the kernel module or the GPU's firmware interface. No
userspace library can provide them, and IronAccelerator does not try:

- Kernel-module plumbing: GSP-RM boot, MMU page tables, PFIFO / PGRAPH
  scheduling, interrupt handling, RM control dispatch, UVM / modeset / DRM
  bridge modules, suspend / resume, Xid recovery, DKMS packaging.
- Pre-GSP architecture support (Maxwell / Pascal / Volta bring-up).
- Overriding the stock driver's product policy: enabling P2P on GeForce,
  resizing BAR1, raising memory clocks past the vendor limit (V100 HBM2
  `NDIV`), CMP-card or SM speed-select unlocks, NVENC session caps. With
  `nvdriver` (or another driver that lifts these) installed, IronAccelerator
  picks up the result automatically: `peer::link_topology`, NVML clocks and
  `nvenc` caps report whatever the kernel driver exposes.
  The same holds for GeForce P2P unlocked by the
  [QuixiAI open-gpu-kernel-modules fork](https://github.com/QuixiAI/open-gpu-kernel-modules)
  (BAR1 P2P) or by the stock driver with the registry keys documented by
  [rtx-p2p](https://github.com/kacper-daftcode/rtx-p2p): `peer::readiness`
  reports the pairs as P2P-capable and checks that BAR1 is large enough,
  that NCCL will use the path, and that the IOMMU is in passthrough.
- vGPU / GRID licence enforcement bypass — not provided at any layer.
