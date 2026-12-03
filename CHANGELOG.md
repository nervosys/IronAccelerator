# Changelog

All notable changes to **IronAccelerator** are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[SemVer](https://semver.org).

## [Unreleased]

## [3.3.0] - 2026-12-03

Mobile SoCs: the Apple Neural Engine through Core ML, Android NPUs (Samsung
Exynos, Google Tensor, Qualcomm) through NNAPI, and Arm / Samsung mobile GPUs
through the existing Vulkan and OpenGL backends.

### Added

- **coreml (new crate):** `ironaccelerator-coreml`. Lists the compute
  devices Core ML can use — CPU, GPU and Neural Engine with its core count
  (`+[MLModel availableComputeDevices]`, macOS 14 / iOS 17) — and loads and
  runs compiled `.mlmodelc` models: `compile_model`, `Model::load` with a
  `ComputeUnits` set, `inputs` / `outputs`, and `predict` over row-major
  multi-array bytes. Bound through `objc2-core-ml`. `tests/coreml_live.rs`
  passes in the macOS CI job (GPU and CPU; the VM has no Neural Engine)
  against a model built there with coremltools.
- **nnapi (new crate):** `ironaccelerator-nnapi`. Loads
  `libneuralnetworks.so` (Android 10+), lists NNAPI devices (name, version,
  type, feature level), and wraps the raw `Model` / `Compilation` /
  `Execution` API, including compilation for explicit devices and
  `getSupportedOperationsForDevices`. Every constant and the operand-type
  layout are pinned to NDK r27c. `tests/nnapi_live.rs` passes on the Android
  16 emulator. `IRON_NNAPI_LIBDIR` adds a search directory.
- **core:** `Vendor::Arm` and `Vendor::Samsung`; `BackendKind::CoreMl` and
  `BackendKind::Nnapi`. All four enums were already `#[non_exhaustive]`.
- **vulkan / opengl:** Arm (`0x13B5`, `ARM`) and Samsung (`0x144D`,
  `Samsung Electronics …`) map to their vendors; mobile GPU vendors are
  `ComputeTier::Mobile` under OpenGL.
- **facade:** `coreml` and `nnapi` features (in `all`, not in the default
  set).
- **ci:** a `mobile` job runs `clippy -D warnings` for `aarch64-apple-ios`,
  `aarch64-linux-android` and the whole workspace on
  `aarch64-unknown-linux-gnu`.
- **docs:** `docs/backends/coreml.md`, `nnapi.md`, and `mobile.md` (which
  backend reaches each SoC's GPU and NPU, and what has run).
- **rocm:** `tests/rocm_compat.rs`, a live test of the `hip_compat` surface:
  `HipDevice` queries against `result::device`, `compile_hip` →
  `HipModule::load`, typed-tuple `LaunchAsync` with scalars, `&`/`&mut`
  buffers and sub-slice views, and cross-stream `record_event` / `join` /
  `wait`. Passes on a Radeon iGPU (gfx1036) with the HIP SDK 7.2; it covers
  the typed `LaunchArgs` marshalling that `rocm_smoke` (`launch_raw`) does
  not.

### Fixed

- **cuda:** did not compile for aarch64 Linux (Jetson, Grace) or Android.
  `Device::name` and the NVRTC log / PTX reads passed `*mut i8` where the
  driver takes `*mut c_char`, which is unsigned on those targets. They now
  cast to `c_char`. The `c_char` → `u8` conversions in the CUDA, ROCm,
  Level Zero, Vulkan and TPU crates no longer trip clippy on those targets.
- **metal:** descriptors claimed `CapabilityFlags::ANE` on every Apple GPU
  without probing for a Neural Engine, which is not a Metal device anyway.
  The flag is gone from Metal; Core ML reports the Neural Engine.
- **opengl:** "Imagination Technologies" (and any vendor string containing
  "ati") was identified as AMD. AMD and ATI now match whole words only.
- **docs:** the README and security audit said nothing links a
  closed-source artifact at build time and nothing runs at build time. On
  Apple targets the Metal and Core ML backends link the OS frameworks, and
  dependencies (`serde_derive`, `objc2`) run build-time code; both
  documents now say so.

### Changed

- **ci:** the `wasm32` job now runs the WebGPU binding tests in headless
  Chrome (`wasm-bindgen-test-runner` at the locked `wasm-bindgen` version,
  the image's chromedriver) instead of only compiling them. They cover the
  host-binding surface; `navigator.gpu` negotiation stays with the host by
  design.
- **rocm-sys:** the crates.io description and crate docs say ROCm 6.x /
  7.x (the loaders and pins have covered ROCm 7 and the Windows HIP SDK 7.2
  since 3.2.2).
- **docs:** the README's ROCm row and roadmap section reflect the hardware
  runs; `paste` (RUSTSEC-2024-0436) is documented as reaching
  `ironaccelerator-metal` through `metal`, not as dev-only.

## [3.2.2] - 2026-12-02

Validated with the AMD HIP SDK 7.2 on a Radeon iGPU (gfx1036). Running the
compiler and library paths on hardware for the first time found three bugs.

### Fixed

- **rocm-sys / rocm:** `hipblasGemmEx` took its compute type as
  `hipDataType`; the C signature (hipBLAS 2.0+) is `hipblasComputeType_t`,
  which is numbered differently. A request for fp32 compute (`R32F`, 0)
  reached hipBLAS as `HIPBLAS_COMPUTE_16F`: fp32 GEMMs failed with
  `HIPBLAS_STATUS_NOT_SUPPORTED`, and fp16 GEMMs ran with fp16
  accumulation. `Blas::gemm_ex` now takes a `ComputeType`. (Changed shape;
  the old signature could not request the intended compute type.)
- **rocm-sys:** `hipblasGetVersion` was a required symbol, but hipBLAS 3.2
  (ROCm 7.2) does not export it (it is newer), so hipBLAS failed to load
  there and `Blas` was unusable. It is now optional
  (`HipblasFns::hipblasGetVersion` is an `Option`); `Blas::version` returns
  `Error::Unsupported` where it is missing.
- **rocm-sys:** the loader now searches `HIP_PATH` / `ROCM_PATH` *before*
  the system path. With the HIP SDK installed on Windows, the HIP runtime
  was taken from the display driver (`amdhip64_6.dll`) while the SDK's
  hipBLAS / rocBLAS loaded the SDK's `amdhip64_7.dll`; passing a stream from
  one runtime to the other crashed in `hipblasSetStream`. Every ROCm library
  now comes from the configured install; without one, the driver's runtime
  is still used.

### Added

- **rocm:** `tests/rocm_blas.rs`, live hipBLAS `sgemm` / `dgemm` / `gemm_ex`
  and hipBLASLt `matmul`, each compared with a CPU reference. hipBLAS passes
  on the gfx1036 iGPU; hipBLASLt skips there (no kernels for that GPU).
  `rocm_smoke` (HIPRTC compile and launch) also passes there, the first
  hardware run of the HIPRTC path.
- **rocm-sys:** ROCm 7 library names (`libamdhip64.so.7`, `amdhip64_7.dll`,
  `libhiprtc.so.7`, `hiprtc0702.dll`, `libhipblas.so.3`,
  `libhipblaslt.so.1`); `HipblasDataType::R32I`; `HIPBLAS_GEMM_DEFAULT`.
  `HipblasComputeType` now lives in `hipblas` (re-exported from
  `hipblaslt`), since both libraries use it.

## [3.2.1] - 2026-12-02

### Added

- **rocm:** `tests/rocm_runtime.rs`, a live test of the compiler-free HIP
  paths (device and attribute queries, `hipMemGetInfo`, allocation, H2D /
  D2H / D2D copies, memset, streams, timing events, `MemPool` reuse). It
  needs only the HIP runtime the AMD display driver installs, and passes on
  a Radeon iGPU (gfx1036) — the first execution of the ROCm backend on AMD
  hardware, and a hardware confirmation of the 3.0.1 `HipDeviceAttribute`
  fix. Gated on a HIP device and `IRON_RUN_GPU_TESTS`.

### Fixed

- **rocm:** `tests/rocm_smoke.rs` skips when HIPRTC is not installed instead
  of panicking; HIPRTC ships with the HIP SDK / ROCm, not the display driver.
- **rocm-sys:** the loader now finds a HIP SDK / ROCm install that is not on
  the loader path: after `IRON_ROCM_LIBDIR` and the system search it tries
  `bin/` and `lib/` under `HIP_PATH` and `ROCM_PATH`, then the newest
  version-stamped DLL there (`hiprtc0605.dll` also finds `hiprtc0607.dll`).
  On Windows, libraries opened by path now resolve their dependencies from
  their own directory (`LOAD_WITH_ALTERED_SEARCH_PATH`); HIPRTC loaded through
  `IRON_ROCM_LIBDIR` previously could not find `hiprtc-builtins*.dll`.
- **docs:** `docs/backends/rocm.md` no longer says ROCm is Linux-only — the AMD
  Windows driver ships the HIP runtime — and documents library discovery and
  live-test status.

## [3.2.0] - 2026-12-02

### Added

- **rocm:** upgraded `pool::MemPool` to the full three-tier recycling design
  matching CUDA (lock-free per-thread front cache via `ThreadLocal<UnsafeCell>`
  → shared `parking_lot::Mutex` back cache → `hipMallocAsync`), with
  `PooledBuf` dereferencing to `DeviceBuf`, `alloc_zeros`, `shrink`, and
  `into_inner`.
- **rocm:** `hip_compat` module mirroring `ironaccelerator_cuda::cudarc_compat`
  (`HipDevice`, `HipSlice`, `HipView`, `HipViewMut`, `HipStream`,
  `HipStreamExt`, `LaunchAsync`, `DevicePtr`, `CodeObject`, `compile_hip`,
  `result::*`) plus `drv` helpers (`Priority`, `ZeroBits`, `LaunchArgs`,
  `Device::mem_get_info`, `DeviceBuf::{alloc_zeros, from_host, try_clone,
  slice, view}`).
- **rocm:** persistent on-disk HIPRTC code-object cache in `kernel`
  (`IRON_ROCM_CO_CACHE`, `IRON_ROCM_CO_CACHE_DIR`).
- **rocm / rocm-sys:** MIOpen FFI (`iron_rocm_sys::miopen`, header-pinned) and
  safe handle/descriptor plumbing (`ironaccelerator_rocm::miopen`); classic
  hipBLAS handle cache (`blas::Blas` + `blas_handle_for`) and expanded
  hipBLASLt `MatmulDesc` / `MatrixLayout` attribute setters + multi-algo
  `heuristics`; `hipMemGetInfo` in `iron_rocm_sys::hip`.
- **dx12:** `DescriptorHeap`, `DescriptorHeapType`, `CpuDescriptorHandle`,
  `GpuDescriptorHandle`, `Context::descriptor_heap`, `dispatch_with_tables`
  (handling the Windows MSVC COM hidden-`RetVal` ABI for
  `GetCPUDescriptorHandleForHeapStart` / `GetGPUDescriptorHandleForHeapStart`);
  async submission (`dispatch_async`, `FenceTicket`, `is_completed`, `wait`,
  `wait_idle`); and size-class recycling `MemPool` — all pinned against
  `d3d12.h` and live-verified on hardware.
- **vulkan:** size-class recycling `compute::MemPool` + `PooledBuffer`,
  live-verified for `VkBuffer` reuse on hardware.
- **levelzero:** `zeDeviceGetCommandQueueGroupProperties` FFI + COMPUTE
  queue-group ordinal selection (header-pinned against `ze_api.h`) and
  USM `compute::MemPool`.
- **metal:** `MTLHeap`-backed `pool::MemPool` (under `cfg(target_vendor = "apple")`)
  with platform-independent bucket math unit tests.
- **tpu:** header-pinned OpenXLA PJRT C-API bindings (`pjrt::PjrtApi`,
  `Client`, `DeviceInfo`, `Buffer`, `LoadedExecutable`, `ProgramFormat`,
  `stablehlo_add_one_f32`), `IRON_PJRT_PLUGIN` loader override, and
  `tests/pjrt_roundtrip.rs`.
- **qnn / qnn-sys:** device-optional contexts (`Context::new_without_device`,
  `from_binary_without_device`, `save_to_file`, `load_from_file`),
  `Graph::retrieve` (`QnnGraph_retrieve`), `OpConfigBuilder`, and
  `tests/context_roundtrip.rs`.
- **docs:** Trainium2 (Trn2) FP8 compilation/runtime guide in
  `docs/backends/neuron.md`, plus compatibility validation notes in
  `docs/backends/{NVDRIVER_PARITY,neuron,qnn}.md` and refreshed
  `ROADMAP.md` / `docs/backends/STATUS.md` / `README.md`.

### Fixed

- **rocm:** `blas::handle_for` now uses double-checked insertion so concurrent
  first-use misses converge on one shared `Arc<BlasLt>`.
- **cuda:** `tests/driver_extras.rs` now gates its four NVRTC compile tests on
  `sys::nvrtc::is_available()` so driver-only NVIDIA hosts (without the CUDA
  Toolkit installed) skip cleanly instead of panicking.

## [3.1.1] - 2026-12-01

### Fixed

- **levelzero:** device and shared allocations passed the command-queue
  group ordinal as `ze_device_mem_alloc_desc_t::ordinal`, which indexes the
  device's memory regions (`zeDeviceGetMemoryProperties`) — a separate index
  space. Both were 0, so behaviour is unchanged today; allocations now name
  memory region 0 explicitly.

## [3.1.0] - 2026-12-01

### Added

- **cuda:** `peer::readiness` builds a `P2pReport` of what CUDA, NVML and
  (on Linux) the kernel say about multi-GPU P2P: framebuffer and BAR1 size
  per device; CUDA link attributes, NVML read / write / atomics status and
  NVML topology level per pair; the driver's active `NVreg_RegistryDwords`.
  Its `P2pFinding`s name the failure modes only visible from userspace: P2P
  blocked by the driver (on GeForce, with the known remedies), a BAR1
  smaller than the framebuffer (persistent peer mappings such as NCCL's will
  not fit; enable Resizable BAR), P2P pairs whose path crosses the CPU
  (NCCL needs `NCCL_P2P_LEVEL=SYS`), a translated-mode IOMMU (`iommu=pt`),
  and P2P-related registry overrides. Report only: nothing is enabled,
  written or reloaded.
- **cuda:** `peer::bandwidth` times `cuMemcpyPeerAsync` between two devices
  (unidirectional, optionally bidirectional) and reports whether the copies
  went direct or were staged through host memory. `peer::is_enabled` probes
  whether peer access is currently enabled, leaving it as it was.
- **cuda:** `nvml::NvmlDevice::topology_common_ancestor`
  (`nvmlDeviceGetTopologyCommonAncestor`, Linux only; not-supported
  elsewhere) and the `TopologyLevel` codes, pinned against `nvml.h`.

## [3.0.2] - 2026-12-01

An audit of the hand-written FFI in the Level Zero, TPU (PJRT), Neuron, QNN
and D3D12 crates against the vendors' published headers. None of the first
four can run on a CI host, so every value, struct offset and prototype is
now pinned by a `header_values` test. D3D12 matched its headers exactly;
its values, struct layouts, IIDs and COM vtable slots are now pinned too.

Released as a patch although some public items change shape
(`ZeDeviceProperties::flags`, the QNN interface table, the Neuron
tensor-set destructor): each corrects a binding that could only misbehave.

### Fixed

- **levelzero:** every `ZE_STRUCTURE_TYPE_*` constant was wrong
  (`DEVICE_PROPERTIES` 0x1 → 0x3, `CONTEXT_DESC` 0x2 → 0xd,
  `COMMAND_QUEUE_DESC` 0x3 → 0xe, `COMMAND_LIST_DESC` 0x4 → 0xf,
  `DEVICE_MEM_ALLOC_DESC` 0xc → 0x15, `HOST_MEM_ALLOC_DESC` 0xd → 0x16,
  `MODULE_DESC` 0xf → 0x1b, `KERNEL_DESC` 0x10 → 0x1d), so the driver saw
  every descriptor as a different structure.
- **levelzero:** `ZeDeviceProperties` was missing `flags` after `deviceId`;
  `subdeviceId` … `numSlices` were each read from the previous field (the
  reported clock was the subdevice id, the slice count was the subslice
  count). Added the `flags` field.
- **neuron:** `nrt_init` takes three arguments
  (`framework, fw_version, fal_version`), not two, and framework 0 is
  `NRT_FRAMEWORK_TYPE_INVALID`; now called as documented,
  `nrt_init(NRT_FRAMEWORK_TYPE_NO_FW, "", "")`.
- **neuron:** `nrt_get_version` fills an `nrt_version_t` (four `uint64_t`
  and two strings) with a `size_t` length, not a `char` buffer with a
  `uint32_t` length. Added `NrtVersion`; `version()` now reads
  `major.minor.patch.maintenance`.
- **neuron:** there is no `nrt_free_tensor_set`; the destructor is
  `void nrt_destroy_tensor_set(nrt_tensor_set_t **)`, so tensor sets leaked.
  `NrtFreeTensorSetFn` / `Loaded::nrt_free_tensor_set` are renamed to
  `NrtDestroyTensorSetFn` / `Loaded::nrt_destroy_tensor_set` with the
  correct prototype.
- **neuron:** `detect_generation` no longer falls back to the runtime
  version: `libnrt` is major version 2 on inf2, trn1 and trn2 alike.
- **qnn-sys:** the `QnnInterface_t` function table is stored inline, not
  behind a pointer — the loader read the first function pointer as the
  table address. Its slot order was also wrong (`backendFree` is slot 8,
  not 4; context entry points precede device ones). `QnnInterfaceV2` now
  mirrors slots 0–43 in header order, every slot is an `Option` (backends
  may leave slots NULL), and providers are selected by core API major 2.
- **qnn-sys:** `QnnGraph_addNode` takes `Qnn_OpConfig_t` by value;
  `QnnOpConfig` is now the full `Qnn_OpConfig_t` layout.
  `Qnn_ContextBinarySize_t` is `uint64_t` (was `usize`), and
  `QnnGraph_executeAsync` takes `notifyFn` before `notifyParam`.
- **qnn:** success is judged on `QNN_GET_ERROR_CODE` (the low 16 bits); the
  high bits of `Qnn_ErrorHandle_t` are reserved for internal tracking.

## [3.0.1] - 2026-12-01

An audit of the hand-written ROCm FFI values against the HIP, hipBLAS-common,
hipBLASLt, hiprtc and RCCL headers. Several enums carried CUDA's numbers,
which HIP does not share.

Released as a patch although two items change shape (the removed
`HipblasLtMatmulDescAttr::{ComputeType, ScaleType}` variants and the
`HipblasLtMatmulAlgo` fields): both could only ever select the wrong
attribute or misread library output.

### Fixed

- **rocm-sys:** `HipDeviceAttribute` — every value except
  `ComputeCapabilityMajor` was CUDA's `CUdevice_attribute` number; HIP's
  `hipDeviceAttribute_t` is numbered differently (e.g. `WarpSize` is 87, not
  10; `ComputeCapabilityMinor` is 61, not 24). `Device::attribute` queried
  the wrong attribute for all of them, including the minor half of
  `compute_capability()`.
- **rocm-sys:** `HipblasStatus` — codes after `NotInitialized` were cuBLAS's
  (3, 7, 11, 13, …); hipBLAS numbers them 2–11 consecutively. Errors were
  decoded as the wrong status or as unknown.
- **rocm-sys:** `HipblasComputeType` — all values were wrong (`F32` was 68,
  is 2; `F16` was 64, is 0), so `MatmulDesc::new` requested a different
  compute type. Added the pedantic and FP8 FNUZ compute types.
- **rocm-sys:** `HipblasLtMatmulDescAttr` — `ScaleA`/`B`/`C`/`D` were one off
  (setting the A scale pointer set `BIAS_DATA_TYPE`), `AmaxD` was 8 (is 14).
  Removed `ComputeType` and `ScaleType`, which are not hipBLASLt attributes
  (their values selected the epilogue-aux attributes); added `BiasDataType`,
  the epilogue-aux attributes and `PointerMode`.
- **rocm-sys:** `HipblasLtMatrixLayoutAttr` — the header order is
  `BatchCount`, `StridedBatchOffset`, `Type`, `Order`, `Rows`, `Cols`, `Ld`
  (0–6); `BatchCount` and `StridedBatchOffset` were 5 and 6.
- **rocm-sys:** `HipblasLtMatmulAlgo` is 24 bytes (`data: [u8; 16]`,
  `max_workspace_bytes: usize`), not 64, so `HipblasLtMatmulHeuristicResult`
  is 56 bytes, not 96: every heuristic result after the first was misread.

### Added

- **rocm-sys:** `HipResult::ErrorIllegalAddress`, `HiprtcResult::Linking`,
  `RcclResult::InProgress`, `RcclDataType::{F8E4M3, F8E5M2}`,
  `HipblasDataType::{R8F_E4M3_FNUZ, R8F_E5M2_FNUZ}` (MI300's native FP8).
- **rocm-sys:** `tests/header_values.rs` pins every corrected value and the
  hipBLASLt struct layouts.

## [3.0.0] - 2026-11-30

A soundness release. Every FFI function in the `-sys` crates returned its
status as a Rust `enum`; a C library returning a code the enum did not list
(a newer driver, a header addition, or one of the many codes never modelled —
`CUresult` named 31 of ~100) was **undefined behaviour**, and the `Other`
catch-all could never be reached on that path. Status types are now integer
newtypes, so every value is representable.

### Changed (breaking)

- **cuda-sys / rocm-sys:** `CUresult`, `CublasStatus`, `CudnnStatus`,
  `CufftResult`, `CuptiResult`, `CurandStatus`, `CusolverStatus`,
  `CusparseStatus`, `CutensorStatus`, `NcclResult`, `NvrtcResult`,
  `HipResult`, `HipblasStatus`, `HiprtcResult`, `RcclResult` — plus the two
  driver-written enums `CUgraphNodeType` (from `cuGraphNodeGetType`) and
  `CUgraphExecUpdateResult_enum` (filled in by `cuGraphExecUpdate`) — are now
  `#[repr(transparent)] struct X(pub u32)` with the known codes as associated
  constants, `from_raw` / `raw` / `name`, and a `Debug` that prints
  `CUresult::IllegalAddress` or `CUresult(12345)`.
  **Migration:** `X::Success`, `==`, and `match` arms on the constants are
  unchanged; add a `_` arm to matches (no exhaustiveness on a newtype); replace
  `status as u32` with `status.raw()`; replace comparisons with `X::Other`
  with `status.name().is_none()` — an unknown code now keeps its value instead
  of collapsing to `Other`.
- Removed the deprecated items announced in 2.x: `CudnnStatus::{AllocFailed,
  InvalidValue, MappingError}`, `CutensorStatus::CuSolverError`, and the no-op
  `ironaccelerator-metal` features `mps` / `mpsgraph` / `mlx` / `coreml`.
- **cuda-sys / cuda:** removed `CU_MEM_CREATE_USAGE_ENCRYPT`. No such bit
  exists in `cuda.h`; its value `0x2` is `CU_MEM_CREATE_USAGE_HW_DECOMPRESS`,
  so `PhysicalAlloc::new(.., true)` requested hardware-decompress memory, not
  encryption (confidential-computing devices protect every allocation without
  a flag). `PhysicalAlloc::new(device, bytes)` drops the `encrypted` argument;
  use `PhysicalAlloc::with_options` and `PhysicalAllocOptions::usage` for the
  real `CU_MEM_CREATE_USAGE_*` bits.

### Fixed

- **cuda:** `blas::MatmulDesc::set_attr_raw_u32` transmuted any `u32` into
  `CublasLtMatmulDescAttr` (undefined behaviour for an undeclared value), and
  its doc named `CUBLASLT_MATMUL_DESC_FAST_ACCUM = 11` — which is really
  `EPILOGUE_AUX_POINTER`; `FAST_ACCUM` is 25. It now calls through a `u32`
  view of the function pointer (same C ABI), and is `unsafe` with a stated
  contract.

### Added

- **cuda:** `blas::MatmulDesc::set_fast_accum(bool)` and
  `CublasLtMatmulDescAttr::FastAccum`; live-tested against cuBLASLt.
- **cuda / cuda-sys — NVML** (`nvml`): per-GPU telemetry — temperature and
  thresholds, power draw / limits / energy, graphics / SM / memory clocks,
  utilization, memory and BAR1, fan, P-state, clock-event reasons, PCIe link
  and throughput, ECC mode and error counts, NVLink state / version /
  capabilities, P2P status between two GPUs, MIG / compute / persistence
  mode, running processes, identity (UUID, serial, VBIOS, PCI) — and the
  privileged controls: locked GPU / memory clocks, application clocks, power
  limit, ECC mode, persistence and compute mode. `NvmlDevice::from_cuda`
  maps a CUDA device to its NVML handle by UUID. Values from `nvml.h` 13.5.
- **cuda / cuda-sys — interop** (`interop`): CUDA IPC memory and event
  handles; exportable VMM allocations (`PhysicalAllocOptions`: POSIX fd,
  Win32 NT handle, fabric) with export / import / retain and access queries;
  dma-buf export (`cuMemGetHandleForAddressRange`) and
  `cuFlushGPUDirectRDMAWrites` for GPUDirect RDMA; pointer attributes and
  `SYNC_MEMOPS`; a `capabilities()` probe over the relevant device
  attributes (20 `CUdevice_attribute` values added).
- **cuda — managed memory** (`managed::ManagedBuf`): `cuMemAllocManaged`,
  host access gated on a context sync, `advise` / `prefetch_to` / range
  attributes where concurrent managed access is supported.
- **cuda — P2P and L2:** `peer::link` / `link_topology` report access, native
  atomics and performance rank per GPU pair (`cuDeviceGetP2PAttribute`);
  `peer::disable`. `Device::set_limit` / `limit` (every `CUlimit`, including
  the persisting-L2 carve-out), `reset_persisting_l2_cache`,
  `Stream::set_access_policy_window`, PCI bus-id lookups.
- **cuda / cuda-sys — video engines** (`nvdec`, `nvenc`): NVDEC capability
  query, decoder, bitstream parser and mapped output frames; NVENC session,
  codec / preset / input-format / capability queries, initialization, encode
  from CUDA device memory, flush. Bound against NVENC / NVDEC API 13.1; the
  encoder refuses to load on an older driver. Struct layouts are checked by
  generated size / offset tests for Windows and Linux.
- **cuda:** `DeviceBuf::alloc_unpooled` (plain `cuMemAlloc`) for consumers
  that reject stream-ordered pool memory, such as NVENC input registration;
  `DeviceBuf::is_stream_ordered`.
- **cuda-sys:** `CUresult` gains `UnsupportedLimit`, `PeerAccessUnsupported`,
  `PeerAccessNotEnabled`, `NotPermitted`, `NotSupported`.

## [2.5.0] - 2026-10-13

### Added

- **cuda:** `drv::AsyncMemPool` — explicit stream-ordered memory pools
  (`cuMemPoolCreate`) with an optional `max_size` cap, `set_release_threshold`,
  `trim_to`, and reserved/used current and high-water accounting.
  `DeviceBuf::alloc_from_pool` allocates from one (`cuMemAllocFromPoolAsync`);
  the buffer frees back to that pool on drop, and a pool/stream device mismatch
  is rejected before reaching the driver. New pools retain freed memory, like
  the default pool. **cuda-sys:** `CUmemPoolProps` (88-byte layout pinned by a
  test) and `cuMemPoolCreate` / `cuMemPoolDestroy` / `cuMemAllocFromPoolAsync`
  / `cuMemPoolTrimTo`.

### Fixed

- **cuda-sys / cuda: retain-on-free on the default memory pool never took
  effect.** `CUmemPool_attribute` was shifted by three against the header
  (`ReleaseThreshold = 1` is really `REUSE_FOLLOW_EVENT_DEPENDENCIES`), so
  `Device::open`'s `RELEASE_THRESHOLD = u64::MAX` silently set an `int`
  boolean that defaults to on, and the default pool kept releasing freed
  memory to the OS at every synchronise. Renumbered to the header (1–3 the
  `Reuse*` flags, 4 the release threshold, 5–8 reserved/used counters) and
  pinned by a unit test plus a live test that reads the threshold back after
  `Device::open`. Measured on an RTX 3090 Ti: a 16-buffer
  free→synchronise→allocate cycle drops from ~6–10 ms to ~20 µs.
- **cuda-sys: FFI values audited against the vendor headers** (CUDA 13.3,
  cuDNN 9.27, cuTENSOR 2.8, NCCL), after the pool-attribute shift showed the
  hand-written tables could drift. Corrected:
  - `CUresult`: 700 is `IllegalAddress`, `LaunchFailed` is 719 — an
    out-of-bounds kernel access was reported as a launch failure.
  - `cudnn`: **37 of 67 constants were wrong**, including the
    `OPERATIONGRAPH_HANDLE` / `EXECUTION_PLAN_HANDLE` attribute IDs (800 / 400,
    not 797 / 305), every `TENSOR_*`, `VARIANT_PACK_*`, `MATMUL_*`,
    `REDUCTION_*` and `OPERATION_POINTWISE_*` attribute, and six pointwise
    modes. A backend graph built from them could not have finalised.
  - `CudnnStatus` used cuDNN 8 numbering (1–14); cuDNN 9 is hierarchical
    (1001, 2000, 3000, 4000, 5000 blocks). All 48 cuDNN 9 codes are now
    variants. `AllocFailed` / `InvalidValue` / `MappingError` are deprecated:
    cuDNN 9 never returns them.
  - `cutensor`: `CutensorComputeDesc` was passed by value as a 1.x integer tag
    where cuTENSOR 2 takes a `cutensorComputeDescriptor_t` pointer, so
    `Contract::build` handed the library address `0x4`. The enum is now a
    selector; `resolve()` reads the exported `CUTENSOR_COMPUTE_DESC_*` global.
    `WorksizePref` was off by one (`MIN/DEFAULT/MAX` are 1/2/3), and
    `INSUFFICIENT_WORKSPACE` is 19 (`CuSolverError`, not a cuTENSOR 2 status,
    is deprecated).
  - `CudaDataType`: `R8F_UE8M0`/`R6F_*`/`R4F_E2M1` are 30–33, and
    `R8F_UE4M3` is an alias of `R8F_E4M3` (28), now an associated const.
  - `CusparseOrder`: `Col = 1`, `Row = 2` (was `Row = 0`, an invalid value).
  - `CuptiResult`: `NotReady`/`NotCompatible`/`NotInitialized`/`NotSupported`
    are 13/14/15/27; `from_raw` no longer `transmute`s codes 10–12 into them.
  Pinned by `cuda-sys/tests/header_values.rs`. cuDNN and cuTENSOR could not
  be run on this host (not installed); the corrections are header-verified,
  not live-tested.
- **cuda:** the live tests in `driver_extras.rs` share a lock: global-mode
  stream capture is invalidated by unsafe calls from any thread, so the
  capture-mode test is not safe alongside concurrent GPU tests.

## [2.4.0] - 2026-10-13

### Fixed

- **cuda:** `cudnn::AttrType` numbered every tag after `PADDING_MODE` wrong.
  `cudnnBackendAttributeType_t` declares `INT32, CHAR, SIGNAL_MODE, FRACTION`
  before `NORM_MODE`, so `NormMode` / `NormFwdPhase` / `RngDistribution` are
  27 / 28 / 29, not 24 / 25 / 26 — setting one of those attributes sent cuDNN
  the wrong type tag. Renumbered, the three missing variants (`Char`,
  `SignalMode`, `Fraction`) added, `IntArray` documented as `CUDNN_TYPE_INT32`,
  and the tail pinned by a unit test.
- **cuda:** `graph::Capture::begin` (and `graph::capture`) ignored its
  `CaptureMode` argument and always captured in `ThreadLocal` mode. The mode is
  now passed to `cuStreamBeginCapture_v2`; a live test replays a captured
  memset in all three modes.

### Changed

- Every public item in the safe crates is documented, and `#![warn(missing_docs)]`
  is on in each, so CI's `clippy -D warnings` keeps it that way (~920 items).
  The `-sys` crates mirror the vendor C headers one-to-one and say so in their
  crate docs instead of paraphrasing each symbol. No `#[doc(hidden)]` anywhere.

## [2.3.1] - 2026-10-13

### Changed

- crates.io descriptions corrected: `ironaccelerator-dx12` now mentions DXIL
  compute dispatch (shipped in 2.0.0, described as probe-only until now), and
  `ironaccelerator-webgpu` no longer claims a compute path — it is a host-bound
  adapter binding.
- CI: `actions/checkout` v4 → v5 (Node 20 runtime deprecated on GitHub
  Actions).

## [2.3.0] - 2026-10-13

### Added

- **FPGA backend** — new `ironaccelerator-fpga` crate and `BackendKind::Fpga`.
  Probes Xilinx Runtime (`libxrt_core`) via `libloading` and enumerates one
  descriptor per device through `xclProbe`. Probe/enumerate only by design:
  FPGA kernels are pre-synthesised bitstreams, so there is no runtime-compile
  path and no `ComputeDevice` impl, and capability is reported empty because it
  is bitstream-defined rather than silicon-defined. Wired into the workspace,
  the facade (`fpga` feature, and `all`), and the device-survey registry.
- **Capability/cost ontology** — `ironaccelerator_core::ontology` declares 27
  operations across the trait surface with their effects (`allocates`,
  `executes`, `compiles`, `transfers`, `blocks`, `unchecked`), plus
  `.well-known/ironstack.json` publishing the IronStack capability manifest.
  Two distinctions the effect set exists to carry: `compute.pipeline` declares
  `compiles` rather than `executes`, since it turns caller-supplied bytes into
  device instructions without running them; and `allocation.as_ptr` is the only
  member of the `unchecked` set, pinned by a test so each further guard-rail
  trade is reviewed individually rather than accumulating. Hand-maintained —
  Rust offers no reflection over trait methods, so no drift test can walk the
  real surface, and the module preamble says so.
- **ROCm depth toward CUDA parity** — `iron_rocm_sys::hiprtc` (HIPRTC FFI, the
  NVRTC analogue), `ironaccelerator_rocm::kernel` (`get_or_compile` plus an
  in-memory module cache, race-free from the start), and
  `ironaccelerator_rocm::pool` (`MemPool` recycling allocator over
  `hipMallocAsync`/`FreeAsync`, bucket math unit-tested). Structurally mirrors
  the validated CUDA design; the device paths are **not yet live-tested**.
- **Hardware validation in CI** — `metal-live` job runs the Metal
  `ComputeDevice` round-trip on GitHub's macOS runners (real Macs with a Metal
  GPU, so this is live validation at no cost), and a new manual-dispatch
  `hardware.yml` workflow carries self-hosted lanes for **CUDA** (NVIDIA),
  **ROCm** (AMD), **Level Zero** (Intel), and **FPGA** (XRT). The CUDA lane
  closes the last and largest hardware gap: it fails if `nvidia-smi` reports no
  GPU — so it cannot pass green having silently skipped — and runs the
  `#[ignore]`-gated `cudarc_compat` round-trips with `-- --ignored`, which run
  nowhere else. New `rocm_smoke` end-to-end test (HIPRTC compile → module load
  → launch → `MemPool` round-trip → cache identity), double-gated on a HIP
  device and `IRON_RUN_GPU_TESTS`. Documented in `docs/backends/CI-HARDWARE.md`.

### Fixed

- **cuda:** the NVRTC module cache was not race-free. `get_or_compile` checked
  under a read lock, dropped it to compile, then unconditionally `insert`ed —
  so two threads missing the same key both compiled and the second `insert`
  overwrote the first's `Arc<Module>`, meaning a caller holding the earlier
  `Arc` saw a *different* `Arc` on its next read for an identical key. Surfaced
  as an intermittent `gpu_smoke` failure. Now a double-checked insert.
- **cuda:** the cuBLASLt, cuDNN, cuSOLVER, cuSPARSE, and cuTENSOR per-ordinal
  handle caches shared the same check-then-act shape. Concurrent first use of
  one ordinal created two handles and the second `insert` orphaned the first,
  defeating the "one shared handle per device ordinal" contract and leaking a
  vendor handle until its `Arc` dropped. Replaced with
  `entry(ord).or_insert(..).clone()` so the first handle to arrive wins; for the
  three stream-rebinding handles (cuDNN/cuSOLVER/cuSPARSE), the caller's stream
  is bound to the *winning* handle after adoption, preserving the
  rebind-on-each-borrow behaviour of the cache-hit path.
- **webgpu:** a shared `TEST_BINDING_LOCK` ends a cross-module race on the
  global binding.
- **metal:** `capabilities()` now derives per-family flags, matching
  `enumerate()` (BF16 mismatch).
- **opengl:** probe the GL version from `GL_VERSION` and guard the GLSL query,
  so an old context skips cleanly instead of panicking.
- **ci:** install the wasm32 target explicitly; install `cargo-audit` with
  `--locked`.
- **docs:** three module-doc intra-doc links pointed at items their crate cannot
  resolve (`xclProbe`, a C symbol; `ironaccelerator_cuda::{kernel, pool::MemPool}`
  from the ROCm crate, which does not depend on it), failing
  `cargo doc -D warnings`. Demoted to plain code spans.

### Changed

- `docs/backends/STATUS.md` rewritten against the 2.2.0 code: the unified
  `ComputeDevice` trait across five backends, corrected Metal/Vulkan/QNN rows,
  and new rows for OpenGL, Level Zero, TPU, Neuron, and FPGA.
- README: race-free cache behaviour and the capability manifest added to the
  design principles; the CI hardware-validation split documented (free Metal /
  self-hosted CUDA+ROCm+Intel+FPGA / cloud-only TPU+Neuron); new Security
  section covering the no-`build.rs` posture, `cargo audit` status, the audited
  `unsafe` surface, and the `workflow_dispatch`-only property of the
  self-hosted lanes.
- `docs/SECURITY_AUDIT.md` refreshed for 2.2.0 across 17 crates: `cargo audit`
  still reports 0 vulnerabilities over 131 dependencies (only the dev-only
  `paste` unmaintained advisory); `unsafe` surface measured at 1,110 tokens
  across 65 files, with the new HIPRTC and XRT FFI vtables in the same reviewed
  shape; new ATT&CK row T1195.002 recording that self-hosted runners are
  `workflow_dispatch`-only, so a fork PR cannot execute on registered hardware;
  and the ROCm `MemPool` use-after-free discipline plus the double-checked cache
  inserts documented under the data-race technique.
- `.well-known/ironstack.json` now states what a driver substrate does *not*
  guard (fast-path memory safety on the `_unchecked` variants; anything above
  the driver line), as NS-ONTO-001 §2.5 requires.
- Non-CUDA hardware integration tests print a greppable `SKIPPED <test>:
  <reason>` line when they return early for a missing device, runtime, or
  shader, so a green hosted-CI run no longer reads as hardware validation.
- Docs synced with the code: CUDA test count (52 functions: 22 unit + 30
  integration, 8 `#[ignore]`d live round-trips), ROCm's HIPRTC runtime compile
  and Neuron's NEFF load/execute (real FFI, untested) described accurately, the
  ROADMAP no longer lists `RUSTDOCFLAGS=-D warnings` as pending (CI's docs job
  already enforces it), stale "scaffold" module docs in the ROCm and facade
  crates rewritten, and `ironaccelerator-fpga` added to the `RELEASE.md`
  publish order.

### Deprecated

- **metal:** the `mps`, `mpsgraph`, `mlx`, and `coreml` features are no-ops —
  nothing in the crate reads them, and those paths are workload-level. Kept for
  SemVer compatibility; scheduled for removal in 3.0.

## [2.2.0] - 2026-07-29

### Added

- **Level Zero joins the unified compute trait.** The Intel oneAPI backend's
  `Context` (SPIR-V module → kernel, shared-USM buffers, launch) now implements
  `ComputeDevice`, the fifth backend on the shared surface. A new `Pipeline`
  bundles the module with its kernel so the module outlives it. Shared USM makes
  `upload`/`download` a `memcpy`. Compiles natively; not run here (no Intel GPU).
  Like Metal, it sets group size at dispatch, so the trait path assumes a 1-D
  group of 64; `Kernel::set_group_size` + `Context::launch` take an explicit
  size.
- **Metal joins the unified compute trait.** New `ironaccelerator-metal`
  `Context` (compute pipeline from a compiled `.metallib`, shared-storage
  buffers, dispatch) implements `ComputeDevice`, making it the fourth backend
  on the shared surface. Uses Apple unified memory, so `upload`/`download` are a
  `memcpy` with no staging. Verified by cross-checking to
  `aarch64-apple-darwin` (default and `mps` features) — not run, as this
  workspace has no macOS host. Metal sets threadgroup size at dispatch, so the
  trait path assumes a 1-D group of 64; `Context::dispatch_sized` takes an
  explicit size.
- **Unified cross-backend compute trait.** New `ComputeDevice` trait in
  `ironaccelerator-core` gives one submission surface — `device_buffer`,
  `upload`, `download`, `pipeline`, `dispatch`, `buffer_len` — implemented by
  the Vulkan `Context`, D3D12 `Context`, and a new OpenGL `GlDevice`. Code
  written against `C: ComputeDevice` runs unchanged on any of them; a single
  generic routine is verified doubling a buffer on both Vulkan and D3D12 across
  every real adapter (2× RTX 3090 Ti + AMD iGPU, plus D3D12 WARP) in the new
  `unified_compute` integration test. The trait uses associated `Buffer` /
  `Pipeline` / `Error` types, so it stays zero-cost (no boxing, no vtable) and
  `no_std`-clean. Bytecode is backend-native — SPIR-V for Vulkan, DXIL for
  D3D12, GLSL source for OpenGL — with no translation layer, matching the
  driver-line scope. WebGPU intentionally does not implement it: its `GPUDevice`
  is host-owned and its submission API is async/JS-side, so there is no device
  handle to hang an impl on. Vulkan's `ComputePipeline` gained
  `with_bindings` + `bind_buffers` to defer buffer binding to dispatch time,
  which the trait needs; the existing `ComputePipeline::new` is now a
  convenience wrapper over them.
- **Vulkan compute API completed and made reachable.** The `compute` module
  (`Context`, `Buffer`, `ComputePipeline`) is now re-exported from the crate
  root — it was implemented but never exposed, so downstream code could not
  reach it. Added the staging round-trip that brings it to parity with the
  D3D12 backend: `Buffer::write_bytes`/`read_bytes` for host-visible memory,
  `Context::copy_buffer`, and `Context::upload`/`download` to move bytes to and
  from device-local memory in one call. `Context::dispatch` now brackets the
  workgroup dispatch with transfer↔shader memory barriers so an `upload` →
  `dispatch` → `download` sequence is correct on discrete GPUs. New
  `list_devices` example and an end-to-end `dispatch` integration test that
  compiles GLSL→SPIR-V with the Vulkan SDK and verifies a real GPU dispatch
  (skips cleanly when no device or compiler is present).
- **OpenGL compute API completed and made reachable.** The `compute` module
  (`Program`, `Ssbo`, `dispatch`, `gl`) and `drv::{info, GlInfo}` are now
  re-exported from the crate root. Added `Ssbo::write_bytes` (in-place update)
  and `Ssbo::read_bytes` (readback via `glGetBufferSubData`) to close the host
  round-trip, plus a runnable doc example of the full buffer → program →
  dispatch → readback flow.
- **OpenGL compute now verified on live hardware.** New `live_compute` test
  stands up a throwaway hidden-window WGL 4.3-core context (via a Windows-only
  `windows-sys` dev-dependency — never a runtime dep) and runs a real dispatch
  through the unified `ComputeDevice` trait, doubling a buffer on the GPU.
  Skips cleanly off Windows or without a 4.3 driver. The unified trait is now
  exercised on live hardware across all three device-owning backends (Vulkan,
  D3D12, OpenGL). Added a README "Cross-vendor compute" section and made the
  core trait's doc example a compiling `no_run` doctest.

### Fixed

- **Metal pipeline no longer assumes a `main` entry point.** MSL reserves
  `main`, so `ComputeDevice::pipeline` now takes the metallib's first kernel
  (`pipeline_first`); `pipeline_named` remains for explicit selection. Level
  Zero's docs now spell out that it consumes OpenCL/SYCL `Kernel`-model SPIR-V
  (pointer args), not Vulkan's descriptor-bound `GLCompute` SPIR-V. Added
  skip-clean `dispatch` tests for both so all five trait backends have one
  (Level Zero runs natively and skips without an Intel device; Metal is
  macOS-gated and cross-checked).
- **`ironaccelerator-metal` now compiles for Apple.** It never did: `blas.rs`
  was compiled unconditionally on Apple but referenced `metal`'s MPS types
  without enabling the `mps` feature, and targeted an `mps::Matrix*` API that
  no longer exists in metal 0.32. `blas.rs` (an MPS-backed GEMM) is also a
  workload-level kernel, which the crate's low-level-only scope excludes, so it
  was removed rather than repaired; GEMM belongs above the driver line.

### Notes

- The D3D12 and WebGPU backends were already feature-complete for their scope:
  D3D12 carries the full submission path plus an end-to-end DXIL dispatch test,
  and WebGPU is host-holds-device by design (the browser retains the
  `GPUDevice`; the crate records the negotiated adapter). No changes were
  needed to either beyond confirming their test suites pass.

## [2.1.1] - 2026-07-28

### Docs

- Re-ran the full cudarc benchmark comparison across several passes on a
  genuinely idle GPU and corrected README figures that the 2.1.0 refresh had
  inflated under contention. Final, multi-run-reproduced numbers: `MemPool`
  alloc/free **~70×** (was ~75–115×; idle cudarc alloc is ~0.7 µs, not 1.2 µs),
  async alloc/free **~2.0×** (was up to 3.0×), host→device **1.08×–1.29×**
  across 256 B–64 MiB with the 4–16 MiB band at **~1.12×** (was 1.22×), stream
  sync **1.5×**, event lifecycle **~1.5×**. Kernel launch is at **parity**
  (~1.0×) — absolute launch time swings 4.5–6.2 µs run-to-run with both
  libraries tracking each other, so the earlier 1.07×/1.45× claims did not
  hold. Device→host remains at parity across the whole sweep. All ~90× MemPool
  references reconciled to ~70×. No code changes — documentation only.

## [2.1.0] - 2026-07-28

### Security

- Refreshed `docs/SECURITY_AUDIT.md` for 2.0.0 against CVE/RustSec, NIST FIPS
  140-3, MITRE ATT&CK, and CMMC 2.0. `cargo audit` reports 0 vulnerabilities
  over 120 dependencies (1 informational dev-only `unmaintained` advisory);
  no build scripts, no network egress in the shipped graph, no embedded
  secrets, no cryptographic module. All CMMC L2 gaps from the 1.2.0 audit are
  closed (advisory scanning now runs in CI). Bumped the `SECURITY.md`
  supported-versions table to 2.0.x.

### Docs

- Refreshed and widened the cudarc benchmark tables in the README with fresh
  measurements on the idle GPU. The paired transfer sweep in
  `examples/ab_vs_cudarc.rs` now spans 256 B → 64 MiB (was four points); the
  README table reports all three transfer shapes across eight sizes. Host→device
  is CI-confirmed faster at every size (1.08×–1.34×, dipping in the PCIe-bound
  256 KiB–1 MiB band); device→host is parity across the whole sweep. Control-plane
  table re-measured (MemPool ~75–115×, async alloc/free 1.7–3.0×, sync ~1.7×,
  launch ~1.45×).
- Rewrote the README performance section into a single coherent cudarc
  comparison. The stale 1.2.0 criterion transfer table — which pre-dated the
  2.0.0 pinned-staging work and showed host→device as a cudarc win on some
  sizes — is replaced by the paired-method results (host→device 1.08–1.31×
  CI-confirmed, device→host at parity). Control-plane wins (MemPool ~90×,
  alloc/free ~2×, sync ~1.5×) kept and relabelled by measurement method. Fixed
  the broken `#performance-posture` anchor and unified the MemPool figure to
  ~90× throughout (was a mix of ~75× and ~90×).

## [2.0.0] - 2026-07-28

### Removed (breaking)

The 1.2.0 scope cut removed the kernels; this one removes the *front end* that
sat above the driver. Everything below has moved to
[IronWorks](https://github.com/nervosys/ironworks), the inference engine that
consumes IronAccelerator. IronAccelerator is now a driver substrate top to
bottom: devices, capability bits, memory, streams, events, kernel launch
geometry, runtime compile, and vendor-library handle plumbing — nothing above
that line.

**`ironaccelerator-core` — six modules deleted:**

- `workload` — `Workload`, `WorkloadKind`, `WorkloadShape`, `Precision`,
  `Phase`.
- `strategy` — `Strategy` (all 17 variants), `StrategyHint`, `StrategyScore`,
  `FlashVariant`.
- `tensor` — `TensorDesc`, `Layout`.
- `quant` — `QuantScheme`, `QuantGranularity`, `QuantParams`, `CalibStats`,
  `Fp8Format`, `fp8_scale_from_absmax`, `fp8_scale_from_history`, and the CPU
  reference quant/dequant entry points (INT8 per-tensor/per-channel sym+asym,
  packed-nibble INT4 per-group).
- `simd` — runtime-dispatched AVX2 / NEON `quant_i8_row` / `dequant_i8_row`.
- `activation` — `silu`, `silu_inplace`, `swiglu`, `swiglu_interleaved`.

**`Backend` trait narrowed to discovery.** `fn plan(&self, device, &Workload)
-> Result<Strategy>` and `fn score(&self, device, &Workload) -> f32` are gone;
the trait is now `kind` / `is_available` / `enumerate` / `capabilities`. Every
backend crate's `plan` impl was removed with it. Implementors get a smaller
trait to satisfy; callers that dispatched through `plan` must select in their
own planner.

**`ironaccelerator-ontology` deleted.** The whole crate — `Ontology`,
`HardwareNode`, `WorkloadClass`, `StrategyClass`, `Optimization`, `Edge`,
`Relation`, `Recommendation`, `FilterSpec`, `RankBy`, `Explanation`, the
`dump` binary, and the compiled-in hardware/workload/strategy graph. Ranking
kernel strategies per part is planner work. The facade's `ontology` feature
and the `agent_plan` example are gone too; `ironaccelerator/all` no longer
implies `ontology`.

**Also removed:**

- `ironaccelerator_vulkan::shader` — `wgsl_to_spirv` and `ShaderError`, along
  with the direct `naga` dependency. Shader translation is a toolchain
  concern, not a driver one; `naga` also now lives inside `wgpu` rather than
  standing alone. Build pipelines from SPIR-V you supply, via
  `compute::ComputePipeline` — the same bring-your-own-image contract the CUDA
  backend has with PTX. (`naga` still appears in `Cargo.lock` as a transitive
  dep of `wgpu`, which `ironaccelerator-webgpu` uses; that is wgpu's own
  internal use, not ours.)
- `ironaccelerator_cuda::blas::epilogue_for` and
  `ironaccelerator_rocm::blas::epilogue_for` — mapped a `Strategy` to an
  epilogue tag. Set the epilogue directly via `MatmulDesc::set_epilogue_raw`.
- `Runtime::plan`, `Runtime::plan_with`, and `Plan` on the facade.

### Added

- **`ironaccelerator-dx12` — new Direct3D 12 backend.** Covers the one GPU
  API on Windows no other backend here reached; every vendor exposes D3D12
  on Windows whether or not a Vulkan ICD is installed, and on Arm-based
  Windows devices it is often the only path. `d3d12.dll` / `dxgi.dll` load
  via `libloading` — never linked — so the crate builds on every target and
  reports unavailable where they are absent. COM is hand-written (vtables
  for `IDXGIFactory1` / `IDXGIAdapter1` / `ID3D12Device`); `windows-sys`
  dropped its Direct3D bindings in 0.60 and the `windows` crate would link
  rather than load. Enumerates hardware adapters (software/WARP filtered
  out), probes feature level, FP64, native 16-bit ops, UMA, and wave ops,
  and hands back an owned `ID3D12Device` from `drv::open`. Enabled with the
  `dx12` feature; included in `all`. New `BackendKind::Dx12`.
- **`ironaccelerator_dx12::compute` — D3D12 compute submission.**
  `Context` owns a COMPUTE queue, allocator, command list, and fence.
  Committed buffers in the DEFAULT / UPLOAD / READBACK heaps, staged
  `upload` / `download` with barriers and fence waits handled, root
  signatures (`root_signature_with_uavs`, or `root_signature_from_blob` to
  take a shader's embedded one), `compute_pipeline` from DXIL, and
  `dispatch`. Buffers bind as root UAVs rather than through descriptor
  tables, which avoids the `GetCPUDescriptorHandleForHeapStart`
  by-value-return ABI trap entirely; textures and samplers would need the
  heap path and are not supported. Shaders are not compiled here — bring
  DXIL, as the CUDA backend takes PTX. Verified end to end on 2× RTX 3090 Ti
  and an AMD integrated GPU.
- `Runtime::devices_with(CapabilityFlags)` — hardware-only filter over the
  device survey, replacing the capability half of what `plan` did.
- `Runtime::available_backends()` and `Runtime::capabilities(backend, device)`
  for live per-device capability queries.
- CI jobs for two configurations nothing was building: `no_std`
  `ironaccelerator-core` (three feature combinations) and
  `wasm32-unknown-unknown`. Both had rotted undetected — see *Fixed*.
- `ironaccelerator-webgpu` binding tests that compile for both native and
  `wasm32`, runnable in a headless browser via `wasm-bindgen-test`.
- `ironaccelerator` gains a `survey` example, replacing the `agent_plan`
  example that the planner removal deleted.

### Performance

Measured with paired back-to-back samples against cudarc 0.19 and a bootstrap
95% CI on the median per-pair ratio (`examples/ab_vs_cudarc.rs`). Ratios are
cudarc ÷ IronAccelerator, so above 1.0 is faster.

| operation | 1 KiB | 64 KiB | 1 MiB | 16 MiB |
|-----------|------:|-------:|------:|-------:|
| host→device | **1.31×** | **1.26×** | **1.08×** | **1.30×** |
| device→host | 0.99× | 1.00× | 1.00× | 1.02× |

- **Large host→device copies stage through pinned memory.** The driver cannot
  DMA out of pageable memory on a non-null stream, so it stages the transfer
  internally, and on large transfers that path is roughly an order of magnitude
  slower than doing it ourselves. cudarc never hit this because its
  `default_stream` is the legacy NULL stream, which takes the driver's
  optimised blocking path — so the earlier comparison was measuring stream
  semantics, not wrapper overhead. `DeviceBuf::copy_from_host` now routes
  multi-chunk transfers through a per-stream ring of four pinned 2 MiB chunks,
  with each chunk's host copy overlapping the previous chunk's DMA. 16 MiB went
  from ~36 ms to ~1.4 ms.
- **The staging `memcpy` is spread across a small worker pool.** Once the
  pipeline is deep enough, that copy — not the DMA — bounds the transfer: one
  core moves ~6 GB/s against a link that takes over 11 GiB/s. At most three
  extra threads, created lazily, page-aligned so no two touch the same page.
  This took 16 MiB H2D from parity to a confirmed win.
- **Synchronous copies pick their path by size.** Below two chunks there is no
  second chunk for a DMA to overlap, so staging's `memcpy` is pure cost;
  `copy_from_host_sync` uses the blocking driver copy there instead
  (211 µs vs 300 µs staged vs 477 µs pageable-async, at 1 MiB).
- **`Stream::drain` polls with `cuStreamQuery`** and only falls through to
  `cuStreamSynchronize` when the driver reports outstanding work. Sound where a
  "dirty" flag would not be: work enqueued on our stream by a vendor library
  holding our raw handle is invisible to us but visible to the driver.
- **Large device→host destinations are prefaulted in parallel.** A `Vec` handed
  back by `dtoh_sync_copy` is freshly mapped, so the copy otherwise takes
  thousands of page faults serialised against the transfer.

Device→host is at parity, and that appears to be structural rather than
unfinished. Both libraries issue one ordering check and one blocking
`cuMemcpyDtoH_v2` against a single async copy engine
(`CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT` is 1 on the test part), so there is
no wrapper work left to remove and no parallelism the hardware offers. Seven
approaches were implemented and measured before concluding this: cached and
uncached `cuMemHostRegister`, chunked D2H staging with serial and with parallel
host legs, a legacy-ordered default stream, a contiguous pinned scratch buffer,
and the buffer-reusing `dtoh_sync_copy_into` path. The reasoning for each is
recorded at its call site so it is not re-attempted.

### Removed (housekeeping)

- `ironaccelerator-core`'s `half` dependency and its `f16` feature, plus its
  `thiserror` dependency. None were referenced anywhere in the crate — the
  error type is hand-written. `ironaccelerator-cuda` keeps its own `half` and
  its own self-contained `f16` feature, which is what the CUDA `f16` paths
  actually use; nothing routed through core's copy.

### Changed (breaking)

- **`ironaccelerator-webgpu` is the browser path only, and no longer depends
  on `wgpu`.** On native it reached nothing Vulkan / Metal / D3D12 / OpenGL
  do not, while costing 98 transitive dependencies and placing a portability
  layer between this workspace and the drivers it exists to wrap. The crate
  now has *no dependencies* beyond `ironaccelerator-core`.

  Because WebGPU adapter negotiation is asynchronous and `Backend` is not,
  the host now negotiates and registers the result via
  `drv::bind_adapter(AdapterInfo)`; the `GPUDevice` stays with the host.
  `AdapterInfo` is plain data in WebGPU's own vocabulary (`vendor` and
  `architecture` are strings — WebGPU deliberately does not expose PCI IDs)
  and no longer re-exports `wgpu` types.

  Removed with it: `compute::Context`, `compute::ComputePipeline`,
  `compute::dispatch`, `Context::storage_buffer{,_init}`, and
  `drv::bind_device`. Buffers and pipelines need the live `GPUDevice`, which
  the host owns — call WebGPU directly from there.

### Fixed

- **`Backend::capabilities(device)` ignored its argument in six backends.**
  Vulkan, Level Zero, Metal, OpenGL, TPU, and Neuron returned a constant, so
  `Runtime::capabilities(kind, n)` could disagree with
  `devices()[n].capability.flags` for the same device on the same host — on a
  machine with a Vulkan ICD, `capabilities` reported `FP32 | FP16 |
  MULTI_STREAM` while `enumerate` reported `FP32 | FP16 | INT8 | WMMA |
  MULTI_STREAM`. Vulkan and Level Zero now derive both from one shared
  `flags_for`, and all six reject an ordinal they never enumerated instead of
  answering for it. A cross-backend test in `runtime_smoke` pins the agreement.
- **Vulkan over-reported `TENSOR_CORES`.** Presence of
  `VK_KHR_cooperative_matrix` set both `WMMA` and `TENSOR_CORES`. The
  extension can be implemented on general ALUs, so it does not establish
  dedicated matrix silicon; only `WMMA` is set now. Level Zero's blanket
  `TENSOR_CORES` for every Xe GPU is dropped for the same reason.
- `ironaccelerator-core` now actually compiles with
  `--no-default-features` (`no_std`). Removing the six std-heavy front-end
  modules cut this from 43 errors to 2 — missing `alloc::boxed::Box` imports in
  `memory.rs` and `stream.rs` — which are now fixed. The crate's
  `#![cfg_attr(not(feature = "std"), no_std)]` was previously aspirational; no
  CI job built that configuration. Backend crates still require `std`.
- **`ironaccelerator-webgpu` could not compile for `wasm32` at all**, despite
  being the WASM backend. `compute.rs` called `Instance::enumerate_adapters`,
  which `wgpu` gates behind `#[cfg(native)]`, with no `cfg` of its own.
  `drv.rs` gated it correctly; `compute.rs` did not. The rewrite removes the
  call entirely, and a CI job now builds the target.
- **`drv::bind_device` never affected `Context`.** Both module docs stated
  that `Context::new` would use a pre-bound device when one was present, but
  `Context::new` never read the `BOUND` cell — it always ran adapter
  negotiation. The documented WASM path was unreachable. Binding is now the
  only path, so the two cannot diverge again.
- `ironaccelerator-cuda` is clippy-clean under `-D warnings` again: elided two
  redundant `KernelArg` lifetimes, simplified the `Ptx::from_src` NUL check and
  the `from_file` UTF-8 conversion, and used `size_of_val` in
  `dtoh_sync_copy_into`. All behaviour-preserving; no signature changed.

### Migration

Consumers of the CUDA driver surface (`drv`, `kernel`, `pool`, `graph`,
`cudarc_compat`, the vendor-library modules, `sys`) are **unaffected** — no
symbol in that surface changed. This break only touches code that used
`ironaccelerator-core`'s workload/strategy vocabulary, the ontology, or the
facade's planner — pin `ironaccelerator-core = "1.2"` if you need that
vocabulary from here, or take it from IronWorks.

## [1.2.0] - 2026-06-04

### Highlights

- **Drop-in replacement for `cudarc` 0.19**, with measurably lower wrapper
  overhead on every host-side hot path (~2× faster alloc/free, ~1.3–1.9×
  faster stream sync). See README and `cudarc_compat` module docs for the
  migration map and bench numbers.
- **New `MemPool` opt-in recycling allocator** for dispatch loops:
  ~10 ns per alloc+free cycle regardless of size, vs ~740 ns for cudarc —
  **~75× faster** by skipping the `cuMemAllocAsync` round-trip entirely
  on the hot path. See `crates/ironaccelerator-cuda/src/pool.rs`.

  Three-tier cache:
    1. **Per-thread, per-bucket front cache** (4-deep fixed array, no
       lock at all — `UnsafeCell` access via a manually-`Sync` wrapper
       in `thread_local::ThreadLocal`). This is the warm path.
    2. **Shared `parking_lot::Mutex<Vec>` back cache** per bucket,
       bounded by `max_per_bucket`. Spills here when the front fills or
       a different thread allocs.
    3. **Driver** (`cuMemAllocAsync`) when both tiers are empty/full.

  `PooledBuf<'p, T>` borrows the pool with a lifetime, so the pool
  doesn't need `Arc` traffic for buffer lifetime management. Use
  `PooledBuf::into_inner()` to detach a buffer for storage beyond the
  pool's lifetime.

  New public methods on `DeviceBuf` to support the pool:
    * `truncate(new_len)` — shrink logical length without re-allocating.
    * `zero_in_place()` — stream-ordered `cuMemsetD8Async`.
    * `unsafe from_raw_parts(stream, ptr, len, capacity_bytes)` —
      rebuild a buffer from an already-allocated pointer.
    * `unsafe detach_ptr() -> CUdeviceptr` — extract the device pointer
      and suppress the buffer's `Drop` for the pointer (keeps the
      `Arc<Stream>` field's `Drop` so the stream's refcount is balanced).

  Note: `MemPool::shrink()` takes `&mut self` (not `&self`) — required
  because draining the per-thread front caches via
  `ThreadLocal::iter_mut` needs unique access. `MemPool::Drop` calls
  `shrink()` so every cached block returns to the driver.
- **Scope tightened** to a pure driver substrate. The CUDA crate no longer
  ships kernels, planners, FP8 recipes, attention/MoE implementations, or
  workload autotuners — they belong to downstream libraries. The surface is
  small enough that an LLM agent can hold the whole API in context.

### Added (CUDA completeness pass)

Six driver primitives commonly needed for "full" CUDA support that the
crate didn't yet expose. Live-GPU smoke tests for each in
`tests/driver_extras.rs` (6 tests, all pass on the reference 2× RTX 3090
Ti box).

* **`Device::uuid()` → `CUuuid`** via `cuDeviceGetUuid_v2`. Stable
  16-byte identifier per physical GPU, useful for naming devices across
  enumerations and across MIG slices.
* **`Function::attribute(attr)` / `set_attribute(attr, v)`** via
  `cuFuncGetAttribute` / `cuFuncSetAttribute`. New
  `sys::driver::CUfunction_attribute` enum exposes the 14 attribute IDs.
  Most importantly: setting `MaxDynamicSharedSizeBytes` is the only way
  to opt in to >48 KiB of dynamic shared memory per block (required for
  most FlashAttention-class kernels), and the cluster-dim attributes
  drive Hopper+ thread-block clusters.
* **`Function::occupancy_max_active_blocks_per_sm(block_size, dyn_shmem)`**
  via `cuOccupancyMaxActiveBlocksPerMultiprocessor`. Returns the
  occupancy bound; multiply by the device's `MultiprocessorCount`
  attribute for occupancy-based grid sizing. Required input for
  `launch_cooperative`.
* **`Function::launch_cooperative(cfg, stream, args)`** via
  `cuLaunchCooperativeKernel`. Same shape as `launch()` but routes
  through the cooperative-groups entry so kernels can call
  `cooperative_groups::this_grid()::sync()`. The kernel must be
  compiled with `--cooperative-groups` and the grid must fit on the
  device concurrently — use the occupancy query above.
* **`Module::global(name)` → `(CUdeviceptr, usize)`** via
  `cuModuleGetGlobal_v2`. Returns the device pointer and byte size of a
  `__constant__` or `__device__` symbol so callers can `memcpy` constants
  into the kernel's address space without a full launch.
* **`DeviceBuf::copy_from_peer_async(&src)`** via `cuMemcpyPeerAsync`.
  Cross-device memcpy bounded by `dst.len == src.len`. Verified on the
  reference dual-GPU box (RTX 3090 Ti pair) with bytes round-tripping
  correctly between devices 0 and 1.

### Added (cudarc compatibility)

- `cudarc_compat::CudaDevice::mem_get_info()` — `(free, total)` device-memory
  bytes via new `cuMemGetInfo_v2` FFI binding.
- `cudarc_compat::CudaDevice::compute_capability()` and `::device_count()`
  aliases for cudarc parity.
- `cudarc_compat::CudaStreamExt::record_event()` — combines `Event::new + record`
  in a single call, mirroring cudarc's `stream.record_event(None)`.
- `cudarc_compat::CudaStreamExt::wait(&event)` — explicit fence helper.
- `cudarc_compat::CudaStreamExt::join(&other)` — cross-stream sync via
  auto-recorded event.
- Module docs in `cudarc_compat` rewritten as a side-by-side API coverage map
  (cudarc 0.19 → IronAccelerator) plus an explicit "differences worth knowing"
  list, agent-readable in one screenful.
- 3 new live-GPU tests in `tests/cudarc_compat.rs` covering the new methods.
- Kernel-launch micro-benchmark added to `benches/vs_cudarc.rs`.
- Runnable end-to-end example at `examples/saxpy_cudarc_style.rs` —
  NVRTC compile + kernel launch + H↔D copy + verification, written to be
  byte-identical to what a cudarc user would write.
- New `pool` module: `MemPool` + `PooledBuf` for per-stream recycling
  allocation. `PooledBuf` derefs to `DeviceBuf` so every existing method
  and trait impl works unchanged. `MemPool::shrink()` drains cached blocks
  back to the driver between epochs. Live-GPU smoke test
  (`tests/pool_smoke.rs`) verifies pointer recycling and >256 MiB bypass.
- `DeviceBuf::truncate`, `zero_in_place`, and `unsafe from_raw_parts` —
  required by `MemPool` to hand out partial views of bucket-rounded
  allocations and reconstruct `DeviceBuf`s for cached pointers.

### Performance

- **`AtomicPtr<DriverFns>` hot-path cache** in `iron_cuda_sys::driver::fns()`
  collapses two `OnceLock` acquires into one Acquire atomic load + null check;
  the cold first-call path keeps the existing init logic.
- **Cached `&'static DriverFns` on every handle** — `Device`, `Stream`,
  `Event`, `Module`, `Function`, `PinnedBuf`, `CapturedGraph`, `GraphExec`
  each store the function-table reference resolved once at construction.
  Hot ops reach the table via a struct-field load, not an atomic.
- **Cached stream priority range** on `Device` (`OnceCell<(i32, i32)>`)
  amortises `cuStreamGetPriorityRange` across every `Stream::new`.
- **Cold-path error construction** — `check()` is `#[inline(always)]` with a
  `#[cold] #[inline(never)] check_err()` companion; the success branch
  compiles to load/test/branch with no Error-enum materialisation.
  `alloc_overflow()` / `pinned_alloc_overflow()` follow the same pattern.
- **Killed an eager `String` allocation** in `DeviceBuf::alloc` — the
  `ok_or(Error { msg: "size overflow".into() })` pattern heap-allocated on
  every successful call. Replaced with `let-else` + a cold helper. **64 KB
  alloc dropped from 491 ns → 340 ns.**
- `#[inline]` on every hot driver call: `Stream::{synchronize, wait_for}`,
  `DeviceBuf::{alloc, alloc_zeros, from_host, copy_from_host, copy_to_host,
  copy_from_device}`, `DeviceBuf::Drop`, `Stream::Drop`, `Event::{record,
  synchronize, Drop}`, `Function::launch`, and every `CudaStreamExt` method.
- `#[inline]` on all 12 vendor library `fns()` accessors in
  `iron_cuda_sys` so cublas / cudnn / nvrtc / etc. lookups inline at the
  call site.

### Removed (scope cleanup)

- `ironaccelerator-cuda::attention`, `flash_attention`, `moe`, `fp8`,
  `fp8_gemm`, `grouped_gemm`, `tune`, `tensor`, `session`, `backend`,
  `memcpy` modules deleted — domain code that belongs in downstream
  libraries. The `Backend` trait registration for CUDA is gone; use the
  CUDA crate directly via `ironaccelerator_cuda::drv` or
  `cudarc_compat`.
- `tests/moe_smoke.rs` deleted.

### Security

- **Release-grade security audit** committed at `docs/SECURITY_AUDIT.md`:
  0 open CVEs across 186 dependencies (cargo audit clean), 0 leaked
  private data, 0 cryptographic primitives in scope (out of scope for
  FIPS 140-3 validation), 618 `unsafe` blocks across 56 files reviewed
  against MITRE ATT&CK supply-chain / memory-corruption / DLL-hijack
  patterns, and a full CMMC 2.0 Level 2 control mapping.
- **`SECURITY.md`** vulnerability-reporting policy added — private
  channel is `opensource@nervosys.ai` or a GitHub Security Advisory.
  Acknowledgement SLA: 3 business days. Fix SLA: 30 days for high.
- **`cargo audit` wired into CI** as a dedicated `audit` job via
  `rustsec/audit-check`. Closes CMMC SI.L2-3.14.3 / RA.L2-3.11.2 by
  scanning every push and PR against the RustSec advisory database.

### Internal

- `Device`/`Stream`/`Event`/etc. methods that took `&Session` now take
  `Device`/`Stream` references directly (Session was a workload-level
  abstraction).
- `fft`, `nccl`, `pinned`, `rng`, `streams`, `graph` modules refactored to
  take their hardware handles explicitly.

### ROCm

Brought the ROCm crate up to the same performance bar as CUDA:

- `iron_rocm_sys::hip::fns()` now uses an `AtomicPtr<HipFns>` hot-path cache
  matching the CUDA pattern (one acquire load + null check on the success
  path; cold first-call goes through the `OnceLock`).
- `Device`, `Stream`, `Event`, `Module`, `Function` each cache
  `&'static HipFns` at construction. Hot ops reach the function table via a
  struct-field load.
- `check()` and `hip()` are `#[inline(always)]` with `#[cold]` error helpers
  (`check_err`, `hip_load_err`).
- `DeviceBuf::alloc` no longer heap-allocates a `String` on every success —
  same eager-`ok_or` fix as CUDA, with a cold `alloc_overflow()` helper.
- `#[inline]` on every hot path: `Stream::{synchronize, wait_for, Drop}`,
  `Event::{record, synchronize, Drop}`, `Device::{bind, attribute}`,
  `Module::Drop`, `Function::launch_raw`, `DeviceBuf::{alloc,
  copy_from_host, copy_to_host, Drop}`.

### Reference benchmarks (RTX 3090 Ti, CUDA 13.2, release build)

| op | Iron | cudarc 0.19 | Δ |
|---|---|---|---|
| stream synchronize empty | ~85 ns | ~109 ns | **1.29×** |
| stream create+destroy | ~888 ns | ~999 ns | **11%** |
| async alloc+free (all sizes) | ~430 ns | ~960 ns | **~2.0×** |
| kernel launch (noop) | ~5.5 µs | ~5.5 µs | parity (FFI-bound) |
| bulk memcpy | parity | parity | PCIe-bound |

## [1.1.0] - 2026-04-18

### Added
- **Vulkan kernels** — `shader::wgsl_to_spirv` compiles WGSL to SPIR-V at
  runtime via `naga 22`; `kernels::axpy_f32` and `kernels::gemm_f32`
  are the first real Vulkan payloads, sharing source with the WebGPU
  backend.
- **WebGPU kernels** — `kernels::GEMM_F32_WGSL` + `kernels::gemm_f32`
  dispatch a naive tiled 16×16 GEMM usable on native (Vulkan / Metal /
  DX12 / GLES) and on WASM browser adapters.
- **OpenGL kernels** — `kernels::axpy_f32` implements SAXPY against the
  glow-loaded GL 4.3+ context as a reference payload for the fallback
  backend.
- **Level Zero compute + runtime** — `compute::Context` (context +
  compute queue + command list), `Context::alloc_device` /
  `alloc_shared`, `Context::load_spirv` / `Module::kernel`, and
  `Context::launch` wire up a full `zeMemAllocDevice` +
  `zeModuleCreate` + `zeKernelCreate` + `zeCommandListAppendLaunchKernel`
  path on Intel GPUs and NPUs.
- **AWS Neuron runtime** — `runtime::Model::{load, execute}` +
  `runtime::TensorSet` wrap `nrt_load` / `nrt_execute` /
  `nrt_allocate_tensor_set` / `nrt_add_tensor_to_tensor_set` so hosts
  can run a compiled NEFF on one or more NeuronCores.
- **Core activations** — `ironaccelerator_core::activation::{silu,
  swiglu, swiglu_interleaved}` — CPU reference for LLaMA-family FFN +
  MoE fused expert blocks.
- **FP8 calibration** — `ironaccelerator_core::quant::{Fp8Format,
  fp8_scale_from_absmax, fp8_scale_from_history}` for
  transformer-engine-style delayed scaling on CUDA + ROCm paths.
- **Asymmetric INT8 ops** — `quant_i8_per_tensor_asym` +
  `dequant_i8_per_tensor_asym` back the existing
  `QuantParams::int8_per_tensor_asym`.
- **NEON quant dispatch** — `aarch64` runtime-feature-gated
  `quant_i8_row_neon` / `dequant_i8_row_neon`.
- **Umbrella integration test** (`crates/ironaccelerator/tests/
  runtime_smoke.rs`) — `Runtime::new()` + reference GEMM planner
  smoke, tolerant of hosts without vendor runtimes.
- **Docs** — top-level `README.md` backend-support matrix with minimum
  vendor-SDK versions, plus a one-file-per-backend set under
  `docs/backends/`.

### Changed
- Test count: 62 → 79 passing (17 new).



### Added
- **TPU backend (`ironaccelerator-tpu`)** — Google Cloud TPU support via the
  **PJRT** C plugin interface. Dynamically loads
  `pjrt_c_api_tpu_plugin.so` / `libtpu.so`, resolves `GetPjrtApi`, and
  enumerates one `DeviceDescriptor` per chip using the Cloud-TPU-VM
  standard env vars (`TPU_ACCELERATOR_TYPE`, `TPU_NUM_DEVICES`,
  `TPU_CHIPS_PER_HOST`). Generation detection covers v4, v5, v5e, v5p,
  and v6e (Trillium) with appropriate capability flags (`BF16`, `INT8`,
  `HBM`, `TENSOR_CORES`, plus `INT4` on v5/v5p/v6e).
- **Level Zero backend (`ironaccelerator-levelzero`)** — oneAPI Level Zero
  backend covering Intel Arc / Flex / Battlemage GPUs **and** Intel NPUs
  (Meteor / Arrow / Lunar Lake VPU). Dynamically loads `ze_loader`,
  calls `zeInit` → `zeDriverGet` → `zeDeviceGet` →
  `zeDeviceGetProperties`, and surfaces GPU vs VPU via `ze_device_type_t`
  with distinct capability flags and compute tiers.
- **Neuron backend (`ironaccelerator-neuron`)** — AWS Trainium and
  Inferentia support via `libnrt`. Loads `nrt_init`,
  `nrt_get_total_nc_count`, and `nrt_get_version`; emits one descriptor
  per NeuronCore. Generation inferred from `NEURON_INSTANCE_TYPE` +
  runtime version, mapping inf1 → Neuron v1, trn1/inf2 → v2, trn2 → v3,
  with `FP8_E4M3` / `FP8_E5M2` + `INT4` for Trainium2.
- `BackendKind::{Tpu, LevelZero, Neuron}` and
  `Vendor::{Google, Aws}` added to the core registry.
- **Core SIMD + quantization primitives** (`ironaccelerator-core::{simd, quant}`).
  - `QuantScheme` with per-tensor / per-channel / per-group granularity and
    symmetric / asymmetric symmetry; `CalibStats` for min-max calibration;
    `QuantParams` for scale + zero-point tables. CPU reference
    `quant_i8_per_channel_sym` / `dequant_i8_per_channel_sym` and packed-nibble
    `quant_u4_per_group_sym` / `dequant_u4_per_group_sym` as the oracle GPU
    dequant kernels are validated against.
  - Runtime-dispatched AVX2 `quant_i8_row` / `dequant_i8_row` with scalar
    fallback on non-x86 or pre-AVX2 hosts.
- **Vulkan backend (`ironaccelerator-vulkan`)** — `ash`-based Vulkan 1.3
  compute backend. Process-wide instance, live physical-device enumeration
  with subgroup size, FP16/INT8 shader features, and `VK_KHR_cooperative_matrix`
  detection. Vendor-ID → `Vendor` mapping; discrete/integrated → `ComputeTier`.
  Feature-gated off on `wasm32`.
- **OpenGL backend (`ironaccelerator-opengl`)** — `glow`-based GL 4.3+
  compute-shader fallback. `bind_current_context(loader)` adopts the calling
  thread's GL context; backend reports unavailable until then. Probes
  `MAX_COMPUTE_WORK_GROUP_*` limits and vendor string.
- **WebGPU backend (`ironaccelerator-webgpu`)** — `wgpu` 22 based backend
  usable both natively (routes to Vulkan/Metal/DX12/GLES) and on WASM as the
  primary browser compute path. Enumerates every adapter; `bind_device` lets
  WASM hosts preselect. Subgroup support surfaced via `CapabilityFlags::WMMA`.
- `BackendKind::{Vulkan, OpenGl, WebGpu}` variants in the core registry.

## [1.0.0] - 2026-04-18

### Added
- **QNN backend (`ironaccelerator-qnn`, `ironaccelerator-qnn-sys`)** — live
  provider-interface loader covering HTP / GPU / CPU / DSP; safe wrapper
  `Backend` / `Device` / `Context` / `Graph` with binary-blob serialise +
  rehydrate; backend enumerates each available target as its own device.
- **FlashAttention-3 via cuDNN v9** (`ironaccelerator-cuda::flash_attention`).
  Builds the full SDPA operation graph — matmul(Q,K^T) → scale → row-max →
  sub → exp → row-sum → div → matmul(P,V) — from raw
  `cudnnBackend*Descriptor*` calls on top of the v0.2 generic `BackendDescr`.
  `HEUR_MODE_A` routes Hopper to fused FA-3 kernels; Ampere to FA-2;
  pre-Ampere to composed kernels. Workspace size query + `VariantPack`
  encoding handled internally.
- **Metal backend** — `metal-rs` + `objc2` deps gated to `target_vendor =
  "apple"`. `drv::Device::all()` enumerates live `MTLDevice`s with Apple
  GPU-family detection (M3/M4 → family 9; M2 → 8; M1 → 7); `drv::Queue`,
  `drv::Buffer`, and `blas::gemm` (F32/F16 via `MPSMatrixMultiplication`)
  plus a reusable `GemmPlan`. Non-Apple hosts keep a probe-only stub.
- `cudnn::BackendDescr::get_attribute` / `get_i64` / `get_descriptor` +
  `adopt_descriptor` for externally-created descriptors.
- **Flash MoE** (`ironaccelerator-cuda::moe`) — fused Mixture-of-Experts
  forward pass. `FlashMoePlan` orchestrates: router GEMM (cuBLASLt) →
  softmax+top-K → histogram + exclusive scan → permute → per-expert
  up-proj / SiLU / down-proj GEMMs → weighted combine. NVRTC kernels
  compiled once via the process-wide cache; reusable `MoeScratch` owns all
  intermediate device buffers. FP16 I/O with FP32 accumulation; top-K ≤ 8.

### Changed
- Workspace version bumped to **1.0.0**. API surface is considered frozen
  per SemVer going forward; breaking changes require a major bump.

## [0.2.0] - 2026-04-17

### Added
- **ROCm backend (`ironaccelerator-rocm`, `ironaccelerator-rocm-sys`)**
  - Hand-written FFI for HIP runtime (`libamdhip64`), hipBLAS, hipBLASLt, RCCL.
  - Safe driver wrapper with `Device`, `Stream`, `Event`, `DeviceBuf<T>`,
    `Module` / `Function` — API-parallel to the CUDA safe layer.
  - `hipblaslt` safe wrapper: `BlasLt`, `MatmulDesc`, `MatrixLayout`,
    `Preference`, heuristic + `matmul` with FP8 scale-pointer support for
    CDNA3 (`gfx942`).
  - Backend enumerates live devices via HIP and maps `gfx` arch codes to
    `ironaccelerator_core::Capability`.
- **Criterion benchmarks** comparing the wrapped driver path against raw
  `libcuda` calls (`crates/ironaccelerator-cuda/benches/gpu_vs_cudart.rs`).
  Wrapper overhead measured at 0% for bulk d2d copy and 1–5 % on
  microsecond-scale control-plane ops.

### Fixed
- **CUDA loader symbol lookup** (`ironaccelerator-cuda-sys::loader`). The
  `libloading::Library::get` contract requires null-terminated symbol bytes;
  the previous `str::as_bytes()` path silently failed on Windows. All symbol
  lookups now go through a null-terminating helper.
- **Windows symbol fallback** in the CUDA driver. `nvcuda.dll` exports
  `cuCtxGetStreamPriorityRange` instead of `cuStreamGetPriorityRange`;
  `load_fns` now falls back to the context-scoped name when the stream-scoped
  one is absent.

### Changed
- License changed from dual MIT/Apache-2.0 to **AGPL-3.0-or-later with a
  commercial option**. See `LICENSING.md`.

## [0.1.0] - 2026-04-16

Initial public release.

### Added
- Workspace skeleton and `ironaccelerator-core` trait surface: `Backend`,
  `BackendRegistry`, `DeviceDescriptor`, `Capability`, `Workload`, `Strategy`.
- **CUDA backend (`ironaccelerator-cuda`, `ironaccelerator-cuda-sys`)**
  - Driver + runtime FFI for CUDA 13.2 via `libloading` (no `cudarc`).
  - Safe wrapper: `Device`, `Stream`, `Event`, `DeviceBuf<T>`, `Module`,
    kernel launch, graph capture, pinned / managed memory.
  - cuBLASLt safe layer with FP8 delayed-scaling support.
  - cuDNN v9, cuSOLVER, cuSPARSE, cuTENSOR, and NCCL safe wrappers.
  - Kernel cache keyed by `(ordinal, image-hash, fn-name)`.
- Scaffolds for ROCm, Metal, and QNN backends.
- Ontology / strategy layer with heuristic scoring.

[2.0.0]: https://github.com/nervosys/IronAccelerator/compare/v1.2.0...v2.0.0
[1.2.0]: https://github.com/nervosys/IronAccelerator/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/nervosys/IronAccelerator/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/nervosys/IronAccelerator/compare/v0.2.0...v1.0.0
[0.2.0]: https://github.com/nervosys/IronAccelerator/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/nervosys/IronAccelerator/releases/tag/v0.1.0
