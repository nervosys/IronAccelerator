# IronAccelerator — Roadmap

Live progress tracker. Each section is a milestone; each bullet is a
deliverable with a status box. Move items to **Shipped** with the version
they land in.

Last updated: **2026-12-02** — workspace at **3.2.0** (ROCm CUDA-parity
features, D3D12 descriptor heaps / async submission / `MemPool`, Vulkan /
Level Zero / Metal `MemPool`, PJRT C-API bindings, QNN device-optional
contexts, and Neuron Trn2 FP8 docs). See the CHANGELOG.

> **Scope.** IronAccelerator is a driver substrate. Kernels, planners,
> workload/strategy types, quantization schemes, CPU reference ops, and the
> accelerator ontology all live in [IronWorks](https://github.com/nervosys/ironworks),
> the inference engine that consumes this crate. Roadmap items below are
> driver-level only.

---

## Status snapshot

Per-backend status lives in one place — [`docs/backends/STATUS.md`](docs/backends/STATUS.md)
— which tracks, for every backend, what the crate actually supplies, what has
run against a live device, and what is still scaffold. It is kept current with
the code; this file deliberately no longer carries a second copy of that table,
because the duplicate is what drifted.

The shape in one paragraph: **CUDA** is the complete driver substrate and the
reference target (including P2P readiness diagnostics and peer bandwidth
probing). **ROCm** matches the CUDA driver-substrate shape in code (three-tier
`MemPool`, `hip_compat`, HIPRTC in-memory + on-disk cache, hipBLAS / hipBLASLt,
and MIOpen handle plumbing; live on an AMD iGPU except hipBLASLt and MIOpen). **Vulkan,
D3D12, OpenGL, Metal, and Level Zero** implement the unified `ComputeDevice`
submission trait — with `MemPool` across D3D12, Vulkan, Metal (`MTLHeap`), and
Level Zero, plus D3D12 descriptor heaps and async fence submission. **QNN, TPU
(PJRT), Neuron, and FPGA** cover their AOT runtimes with header-pinned FFI
bindings (PJRT C-API client/compile/execute, QNN device-optional contexts and
binary serialization, Neuron NEFF load/execute + Trn2 FP8 path, XRT FPGA
enumeration). **Core ML and NNAPI** reach phone NPUs — the Apple Neural
Engine and Android accelerators such as the Samsung Exynos NPU — and phone
GPUs go through Vulkan and Metal (see
[`docs/backends/mobile.md`](docs/backends/mobile.md)).

Workspace: `cargo build --workspace --features ironaccelerator/all` clean;
`cargo test --workspace --all-features` green (114 passed, 7 `#[ignore]`d for
GPU, 0 failed) and `cargo clippy --workspace --all-features --all-targets
-- -D warnings` clean, as of 2026-09-09.

---

## Open driver-level work

What remains at the driver line, by backend. Software-implementable items are
complete across the workspace; the remaining unticked boxes below are
hardware-gated validation lanes that require the target vendor silicon.

### Cross-backend plumbing

- [x] Umbrella `ironaccelerator::init()` registers every compiled-in
      backend (rocm / metal / qnn / vulkan / opengl / dx12 / webgpu /
      tpu / levelzero / neuron / fpga / coreml / nnapi; CUDA has no
      `Backend` impl by design).
- [x] Feature flags on the umbrella crate for every backend + `all`.
- [x] `BackendRegistry::describe_all()` — one-shot enumerate across
      every available backend.
- [x] Integration test that spins up `Runtime::new()` and surveys devices
      + capability bits across every registered backend.
      (`crates/ironaccelerator/tests/runtime_smoke.rs`)
- [x] `Backend` trait reduced to discovery only — `kind`, `is_available`,
      `enumerate`, `capabilities`. Strategy selection moved to IronWorks.

### CUDA

- [x] Complete driver substrate — the reference target for every other
      backend. Device / Stream / Event / DeviceBuf / Module / Function,
      NVRTC compile + disk cache, 12 vendor libraries, `MemPool`,
      `cudarc_compat`.
- [x] Race-free NVRTC module cache and vendor-handle caches
      (double-checked insert; both were check-then-act).
- [x] Live hardware lane in CI — `hardware.yml` (lane: `cuda`) on a
      `[self-hosted, linux, cuda]` runner. Fails if `nvidia-smi` reports
      no GPU, so it cannot pass green having skipped, and runs the
      `#[ignore]`-gated `cudarc_compat` round-trips that execute nowhere
      else. **Needs an NVIDIA runner registered to actually run.**
- [x] CI's docs job enforces `RUSTDOCFLAGS=-D warnings` (see *Docs + release
      engineering*).
- [x] Explicit stream-ordered pools: `drv::AsyncMemPool` +
      `DeviceBuf::alloc_from_pool`, live-tested. Default-pool retain-on-free
      now actually applied (the attribute enum was shifted until 2.5.0).

### ROCm

The closest follower to CUDA, and the largest open gap in the workspace.

- [x] HIP driver wrappers (Device / Stream / Event / DeviceBuf / Module).
- [x] `iron_rocm_sys::hiprtc` — HIPRTC FFI, the NVRTC analogue.
- [x] `kernel::get_or_compile` + in-memory module cache, race-free from
      the start.
- [x] `pool::MemPool` — recycling allocator over
      `hipMallocAsync`/`FreeAsync`, shared-freelist tier; bucket math
      unit-tested.
- [x] `rocm_smoke` end-to-end test, double-gated on a HIP device and
      `IRON_RUN_GPU_TESTS`, plus the `rocm` lane in `hardware.yml`.
- [x] **Run the runtime path.** `tests/rocm_runtime.rs` passes on an AMD
      Radeon iGPU (gfx1036) using only the display driver's HIP runtime:
      device queries, memory, copies, memset, streams, events, `MemPool`.
- [x] **Run the compiler and hipBLAS paths.** With the HIP SDK 7.2 on the
      same iGPU: HIPRTC compile + launch (`rocm_smoke`) and hipBLAS
      `sgemm` / `dgemm` / `gemm_ex` against a CPU reference (`rocm_blas`).
- [ ] **Run hipBLASLt and MIOpen.** hipBLASLt has no kernels for gfx1036 and
      the Windows HIP SDK has no MIOpen; both need a supported GPU (RDNA3+ or
      Instinct) under Linux ROCm.
- [x] Lock-free per-thread front cache for `MemPool` (CUDA's ~70× tier)
      + on-disk HIPRTC code-object cache.
- [x] `hip_compat` surface mirroring `cudarc_compat`.
- [x] hipBLASLt attribute depth + classic hipBLAS handle cache (race-free)
      + MIOpen FFI and safe handle/descriptor plumbing (`miopen`).

### Vulkan

- [x] Instance + physical-device enumeration (subgroup, FP16/INT8,
      cooperative-matrix).
- [x] `compute::Context` (logical device + compute queue + command
      pool + memory-type lookup).
- [x] `compute::Buffer` (device-local + host-visible) with
      map/unmap.
- [x] `compute::ComputePipeline` (SPIR-V + descriptor set + storage
      buffers).
- [x] One-shot `Context::dispatch` (submit + wait).

> The SAXPY/GEMM WGSL kernels and the `naga`-backed `shader::wgsl_to_spirv`
> that compiled them were removed — kernels in 1.2.0, the shader front-end
> in 2.0.0. Both sat above the driver line. `ComputePipeline` takes SPIR-V
> you supply.

### Direct3D 12

- [x] `libloading` probe of `d3d12.dll` + `dxgi.dll`, hand-written COM
      vtables, DXGI adapter walk with software adapters filtered out.
- [x] `CheckFeatureSupport` probes: feature level, FP64, native 16-bit
      ops, UMA, wave ops + lane counts.
- [x] `drv::open(ordinal)` → owned `ID3D12Device`, released on drop.
- [x] Verified on real hardware (2× RTX 3090 Ti + AMD iGPU), matching
      `Win32_VideoController` in count and order.
- [x] Command queue / allocator / list wrappers + fence sync.
- [x] Committed resources in the DEFAULT / UPLOAD / READBACK heaps, with
      staged `upload` / `download` and resource barriers.
- [x] Root signature (root UAVs) + compute pipeline from DXIL + dispatch.
- [x] Dispatch test against live adapters — verified doubling 1024 floats
      on 2× RTX 3090 Ti and an AMD iGPU.
- [x] Descriptor heaps (`DescriptorHeap`, `CpuDescriptorHandle`,
      `GpuDescriptorHandle`, `dispatch_with_tables`), handling the Windows
      MSVC COM hidden-`RetVal` ABI for `GetCPUDescriptorHandleForHeapStart` /
      `GetGPUDescriptorHandleForHeapStart` — live-verified on hardware.
- [x] `MemPool` recycling buffer pool + async submission (`dispatch_async`,
      `FenceTicket`, `is_completed`, `wait`) — live-verified on hardware.

### WebGPU (browser only)

- [x] Host-bound `AdapterInfo` model — the host awaits `requestAdapter()`
      / `requestDevice()` and registers the result; the `GPUDevice` stays
      with the host.
- [x] Zero dependencies; builds for `wasm32-unknown-unknown` (it could
      not before 2.0.0) and is covered by a CI job.
- [x] Fallback (software) adapters recorded but never offered.
- [x] WASM smoke-test harness using `wasm-bindgen-test`
      (`tests/wasm_binding.rs`), run in headless Chrome in CI.

> The native `wgpu` path was removed in 2.0.0. On native it reached
> nothing Vulkan / Metal / D3D12 / OpenGL do not, at the cost of 98
> transitive dependencies and a layer of indirection above the driver.

### OpenGL

- [x] `bind_current_context(loader)` + 4.3 probe.
- [x] `compute::Program` (compile + link a GLSL `#version 430`
      compute shader).
- [x] SSBO helpers (`glBufferStorage` + `glBindBufferBase`).
- [x] `dispatch` that wraps `glDispatchCompute` + `glMemoryBarrier`.
- [x] SAXPY GLSL kernel (`kernels::axpy_f32`) mirroring the Vulkan one.

### TPU (PJRT)

- [x] Plugin loader (`GetPjrtApi` symbol probe).
- [x] Env-driven topology (`TPU_ACCELERATOR_TYPE`, `TPU_NUM_DEVICES`).
- [x] Real `PJRT_Client_Create` + `PJRT_Client_Devices` walk
      (`pjrt::Client`, header-pinned against OpenXLA `pjrt_c_api.h`).
- [x] StableHLO / HLO compile wrapper (`pjrt::Client::compile` via
      `PJRT_Client_Compile` + `stablehlo_add_one_f32` helper).
- [x] `PJRT_LoadedExecutable_Execute` round-trip test
      (`tests/pjrt_roundtrip.rs`, ready for a TPU VM or PJRT plugin).

### Level Zero

- [x] `ze_loader` dynamic load + `zeInit` + device walk.
- [x] `Context` (`zeContextCreate` + `zeCommandQueueCreate` +
      `zeCommandListCreate`).
- [x] Buffer allocation via `zeMemAllocDevice` / `zeMemAllocShared`
      (`Context::alloc_device`, `Context::alloc_shared`).
- [x] SPIR-V module load (`Context::load_spirv`) + `zeKernelCreate`
      + dispatch via `zeCommandListAppendLaunchKernel`
      (`Module::kernel` + `Context::launch`).
- [ ] NPU (VPU) path: verify the same pipeline works on Meteor Lake
      NPU driver.

### AWS Neuron

- [x] `libnrt` load + `nrt_get_total_nc_count` + generation detection.
- [x] `nrt_load` a NEFF binary into a NeuronCore
      (`runtime::Model::load`).
- [x] `nrt_execute` with tensor I/O (`runtime::Model::execute`,
      `runtime::TensorSet`).
- [x] Trn2 FP8 path documentation (`docs/backends/neuron.md`).

### QNN

- [x] Provider loader + `Backend`/`Device`/`Context` (including
      `Context::new_without_device` for null-device providers like QNN CPU) /
      `Graph` (`new`, `retrieve`, `finalize`, `execute_raw`) / `OpConfigBuilder`.
- [ ] Runtime `Graph::execute` tested end-to-end on a Hexagon HDK box.
- [x] Serialise + rehydrate a compiled context/graph through a temp file
      round-trip (`Context::save_to_file` / `load_from_file`,
      `tests/context_roundtrip.rs`).

### FPGA (XRT)

- [x] `libxrt_core` `libloading` probe + `xclProbe` enumeration, one
      descriptor per device; wired into the facade and the registry.
- [x] `fpga` lane in `hardware.yml` for a `[self-hosted, linux, fpga]`
      runner.
- [ ] Run the lane against a real Alveo / Versal card.

> Probe/enumerate is the **endpoint** here, not a gap. FPGA kernels are
> pre-synthesised bitstreams, so there is no runtime-compile path and no
> `ComputeDevice` impl to write; capability is bitstream-defined rather
> than silicon-defined and is reported empty.

### Mobile SoCs (Core ML, NNAPI, phone GPUs)

- [x] Core ML: device list with the Neural Engine and its core count;
      `.mlmodelc` compile / load / predict (`ironaccelerator-coreml`).
- [x] NNAPI: device list and the raw model / compile / execute API
      (`ironaccelerator-nnapi`), header-pinned to NDK r27c and run on the
      Android 16 emulator.
- [x] Arm (Mali) and Samsung (Xclipse) GPU vendor IDs in Vulkan and OpenGL.
- [x] CI clippy checks for `aarch64-apple-ios`, `aarch64-linux-android`
      and `aarch64-unknown-linux-gnu`.
- [ ] Confirm Neural Engine placement on an iPhone, iPad or bare-metal Mac.
- [ ] Run NNAPI on a real NPU: a Samsung Exynos phone, a Pixel (Tensor TPU).
- [ ] Vulkan compute on a phone GPU (Xclipse, Mali, Adreno), and confirm
      the Xclipse vendor ID (`0x144D`) from a `vulkaninfo` dump.

### Moved out of scope

Shipped in 1.0/1.1, removed from IronAccelerator in the driver-substrate
cut. Tracked in IronWorks from here on — see the CHANGELOG's
`Removed (breaking)` entry for the full symbol list.

- Quantization schemes + calibration (`QuantScheme`, `CalibStats`,
  `QuantParams`, FP8 scale calibration).
- CPU reference / SIMD oracles (`core::simd`, `core::activation`).
- Workload + strategy descriptors and the heuristic planner.
- The accelerator ontology crate (`ironaccelerator-ontology`).
- Flash MoE, grouped GEMM, and every other kernel-level deliverable.
- WGSL → SPIR-V translation (`vulkan::shader`) and the `naga` dependency.
- The native `wgpu` WebGPU path; D3D12 now covers the Windows gap it
  was reaching for, directly.

### Docs + release engineering

- [x] `README.md` matrix of backends + minimum vendor-SDK versions.
- [x] `docs/backends/` one file per backend with build-time + runtime
      prerequisites (11 backend files).
- [x] CI matrix: Linux (CUDA / ROCm / Level Zero / Vulkan / Neuron /
      TPU), Windows (CUDA / Vulkan / OpenGL / D3D12 / Level Zero), macOS
      (Metal / WebGPU / OpenGL) — `.github/workflows/ci.yml`
      `feature-matrix` job compiles the umbrella crate under each
      feature combination; no vendor SDK linked, every backend loads
      via `libloading`.
- [x] `no-std` job building `ironaccelerator-core` without default
      features, and a `wasm32-unknown-unknown` job for the WebGPU
      backend. Both configurations had rotted undetected before 2.0.0
      because nothing in CI built them.
- [x] Public-API review: no `#[doc(hidden)]` anywhere; every `pub` item in
      the safe crates documented and `#![warn(missing_docs)]` enforced via
      CI clippy. `-sys` crates mirror vendor headers 1:1 and defer to them.
- [x] `docs/backends/CI-HARDWARE.md` — the three tiers of hardware path
      (free on hosted / self-hosted / no path GitHub can offer) and how
      to register a runner for each lane.
- [x] `docs/backends/STATUS.md` is the single source of per-backend
      status; this file points at it rather than duplicating it.
- [x] `CHANGELOG.md` `[1.1.0]` entry cut; workspace version bumped
      to **1.1.0**. (Git tag is operator-driven — push when ready.)
- [x] Cut **2.3.0** from the `[Unreleased]` entry — FPGA backend and
      capability ontology are additive. (crates.io publish is operator-driven.)

---

## Post-1.1 parking lot

Known-useful driver-level work that isn't blocking the next minor:

- CoreML / ANE bridge via `objc2-core-ml`.
- Python bindings (`pyo3`) once the API is frozen.
- `#[no_std]` feature for embedded NPU targets.
- MIOpen handle plumbing (ROCm convolution + fused ops).
- rocFFT / rocRAND / rocSOLVER / rocSPARSE safe wrappers.
- HIPRTC *disk* cache, matching the CUDA NVRTC shape (the runtime
  compile and in-memory cache shipped in the unreleased work).
- NVLink / xGMI / NVSwitch topology *reporting* (planning is a consumer
  concern).
- WASM compute benchmarks vs. native Vulkan + Metal.

Kernel- and planner-level ideas that used to live here (grouped GEMM,
FlashAttention variants, Triton-style JIT, MLX kernels) belong to IronWorks.

---

## Shipped

### 3.3.0 — 2026-12-03

- Mobile SoCs. New `ironaccelerator-coreml` (Apple Neural Engine, CPU and
  GPU through Core ML) and `ironaccelerator-nnapi` (Android NPUs such as the
  Samsung Exynos NPU and Google Tensor TPU) backends; Arm and Samsung GPU
  vendors in Vulkan and OpenGL; CI clippy checks for iOS, Android and
  aarch64 Linux. The aarch64 check found the CUDA crate did not compile for
  Jetson / Grace (`c_char` signedness), now fixed. Metal no longer claims
  the Neural Engine.

### 3.2.2 — 2026-12-02

- HIPRTC and hipBLAS run on AMD hardware (HIP SDK 7.2, gfx1036 iGPU). That
  run fixed `hipblasGemmEx`'s compute-type parameter, made
  `hipblasGetVersion` optional so hipBLAS loads on ROCm 7.2, and made the
  loader take every ROCm library, the HIP runtime included, from the
  configured install.

### 3.2.1 — 2026-12-02

- ROCm runs on AMD hardware for the first time: `tests/rocm_runtime.rs`
  passes on a Radeon iGPU (gfx1036) with only the driver's HIP runtime. The
  ROCm loader now finds HIP SDK / ROCm installs through `HIP_PATH` /
  `ROCM_PATH` and resolves Windows DLL dependencies beside the library.

### 3.2.0 — 2026-12-02

- ROCm three-tier lock-free `MemPool`, `hip_compat`, persistent on-disk HIPRTC
  code-object cache, classic hipBLAS + expanded hipBLASLt attributes, and
  MIOpen FFI + safe wrappers; D3D12 descriptor heaps, async fence submission,
  and `MemPool`; Vulkan, Level Zero (with COMPUTE queue-group probe), and Metal
  (`MTLHeap`) `MemPool`s; header-pinned TPU PJRT C-API client/compile/execute
  bindings; QNN device-optional contexts, `Graph::retrieve`, and
  `OpConfigBuilder`; and Neuron Trn2 FP8 documentation.

### 3.1.1 — 2026-12-01

- Level Zero device/shared USM allocations explicitly target device-memory
  region ordinal 0 instead of reusing the command-queue group ordinal.

### 3.1.0 — 2026-12-01

- CUDA `peer::readiness` (`P2pReport` + typed `P2pFinding`s), `peer::bandwidth`
  uni/bidirectional `cuMemcpyPeerAsync` probe, `peer::is_enabled`, and NVML
  `topology_common_ancestor`.

### 3.0.2 — 2026-12-01

- FFI values, struct layouts, and signatures audited against vendor headers and
  pinned via `header_values` tests across Level Zero, TPU (PJRT), Neuron, QNN,
  and D3D12.

### 3.0.1 — 2026-12-01

- `ironaccelerator-rocm-sys` FFI enums and hipBLASLt struct layouts audited
  against ROCm headers and pinned via `tests/header_values.rs`.

### 3.0.0 — 2026-11-30

- Soundness: every C-written status/code in `cuda-sys` and `rocm-sys` is a
  `u32` newtype (no UB on an unmodelled code). Deprecated 2.x items removed.

### 2.5.0 — 2026-10-13

- `drv::AsyncMemPool` explicit pools; default-pool retain-on-free actually
  applied. `cuda-sys` FFI values audited against CUDA 13.3 / cuDNN 9.27 /
  cuTENSOR 2.8 headers (cuDNN graph IDs, cuTENSOR compute descriptor,
  `CUresult` 700/719, and more).

### 2.4.0 — 2026-10-13

- Public-API review: every safe-crate `pub` item documented,
  `missing_docs` enforced. cuDNN `AttrType` tags corrected; `graph::Capture`
  honours `CaptureMode`.

### 2.3.0 — 2026-10-13

- FPGA backend (XRT probe/enumerate), capability/cost ontology +
  `.well-known/ironstack.json`, ROCm HIPRTC + module cache + `MemPool`
  shared tier, self-hosted CUDA/ROCm/Intel/FPGA hardware lanes, Metal live
  on hosted CI, race-free CUDA caches. Full list in the CHANGELOG.

### 1.1.0 — 2026-04-18

- Vulkan `kernels::axpy_f32` + `kernels::gemm_f32` driven by
  `shader::wgsl_to_spirv` (naga WGSL → SPIR-V).
- WebGPU `kernels::axpy_f32` + naive tiled `kernels::gemm_f32`; shared
  WGSL source with Vulkan.
- OpenGL `kernels::axpy_f32` (GLSL `#version 430`).
- Level Zero compute stack: context + queue + list + device/shared
  USM allocation + SPIR-V module load + kernel create + launch.
- AWS Neuron `runtime::Model::load` / `runtime::Model::execute`
  (NEFF binary → NeuronCore).
- Core `activation::{silu, swiglu, swiglu_interleaved}` CPU refs.
- Core `quant::{Fp8Format, fp8_scale_from_absmax,
  fp8_scale_from_history}` for transformer-engine FP8 calibration.
- Core `quant_i8_per_tensor_asym` / `dequant_i8_per_tensor_asym`.
- NEON (`aarch64`) runtime dispatch for `quant_i8_row` /
  `dequant_i8_row`.
- Umbrella `runtime_smoke` integration test.
- README backend matrix + minimum vendor-SDK versions;
  `docs/backends/` one file per backend.
- CI `feature-matrix` job that builds the umbrella crate per-OS
  against every feasible backend combination.

### 1.0.0 — 2026-04-18

- CUDA / ROCm / Metal / QNN backends enumerate live devices.
- FlashAttention-3 via cuDNN v9 backend-descriptor graph.
- Metal GEMM via `MPSMatrixMultiplication`.
- Version bump + SemVer freeze.
- Flash MoE (`ironaccelerator-cuda::moe`).
- Core SIMD (AVX2 row-wise INT8 quant/dequant).
- Core quantization primitives (INT8 per-channel + per-tensor; INT4
  per-group symmetric with packed-nibble storage).
- Vulkan / OpenGL / WebGPU backends (enumeration + compute scaffold for
  Vulkan and WebGPU).
- Google TPU backend via PJRT plugin loader.
- Intel Level Zero backend (GPU + NPU).
- AWS Neuron backend (Trainium / Inferentia).
- Umbrella `ironaccelerator::init()` registers every compiled-in
  backend; feature-gated `all`.

### 0.2.0 — 2026-04-17

- ROCm sys + safe wrappers; hipBLASLt FP8 for gfx942.
- CUDA loader null-termination + Windows symbol fallback fixes.
- Criterion benches (wrapped vs raw driver paths).
- AGPL-3.0 + commercial dual license.

### 0.1.0 — 2026-04-16

- Workspace skeleton, `ironaccelerator-core` trait surface.
- CUDA sys + safe wrappers (driver / runtime / NVRTC / cuBLAS(Lt) /
  cuDNN / cuRAND / cuSPARSE / cuSOLVER / cuFFT / cuTENSOR / NCCL).
- Ontology + strategy + heuristic planner.
