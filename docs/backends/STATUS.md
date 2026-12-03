# Backend hardware support — honest status

This doc tracks what each backend crate actually supplies, what's tested
against a live device, and what's still scaffold, as of **3.3.0**. The CUDA
crate is the reference target; "parity with CUDA" below means matching the same
driver-substrate surface shape (Device / Stream / Event / DeviceBuf / Module /
Function / kernel compile / memcpy / library handles).

Two distinct surfaces run through these crates, and a backend can supply one
without the other:

- **Full driver substrate** — the CUDA-shaped stack (Device/Stream/Event/
  DeviceBuf/Module/Function + vendor-library handles + runtime kernel compile).
  Only CUDA is complete here; ROCm is the closest follower.
- **Unified `ComputeDevice` trait** (`ironaccelerator-core`) — a
  least-common-denominator *compute-submission* surface (upload / pipeline /
  dispatch / download) implemented by the five backends that own a device
  handle and consume caller-supplied bytecode. See
  [Cross-vendor compute](#cross-vendor-compute) below.

| Backend            | Driver wrappers        | `ComputeDevice` | Vendor libs            | Runtime kernel compile      | Live-GPU tests                | cudarc-shaped compat | MemPool equivalent |
| ------------------ | ---------------------- | --------------- | ---------------------- | --------------------------- | ----------------------------- | -------------------- | ------------------ |
| **CUDA**           | ✅ full                | n/a (own stack) | ✅ 15 libs             | ✅ NVRTC + disk cache       | ✅ 52+ test fns, `cuda` CI lane | ✅ `cudarc_compat`   | ✅ `MemPool`       |
| **D3D12**          | ✅ enumerate + compute + heaps + async | ✅ | n/a                    | ❌ bring your own DXIL      | ✅ dispatch + heaps + pool on 3 adapters | ❌         | ✅ `MemPool`       |
| **Vulkan**         | ✅ enumerate + compute | ✅              | n/a                    | ❌ bring your own SPIR-V    | ✅ dispatch + pool on 3 devices | ❌                 | ✅ `MemPool`       |
| **OpenGL**         | ✅ enumerate + compute | ✅              | n/a                    | ✅ GLSL (driver compiles)   | ✅ dispatch on WGL 4.3         | ❌                   | ❌                 |
| **Metal**          | ✅ enumerate + compute | ✅              | ⏳ (MPS dropped as workload-level) | ❌ bring your own `.metallib` | ✅ `metal-live` on hosted CI  | ❌               | ✅ `MTLHeap` `MemPool` † |
| **Level Zero**     | ✅ enumerate + compute + queue-group probe | ✅ | n/a          | ❌ bring your own SPIR-V    | ⏳ header-pinned; needs Intel GPU | ❌               | ✅ `MemPool` †     |
| **ROCm**           | ✅ HIP full            | ❌              | ✅ hipBLAS (live); hipBLASLt + MIOpen † | ✅ HIPRTC + disk cache   | ✅ runtime, HIPRTC, hipBLAS on a gfx1036 iGPU; ⏳ hipBLASLt / MIOpen | ✅ `hip_compat`      | ✅ 3-tier `MemPool` |
| **Qualcomm (QNN)** | ✅ AOT graph substrate (header-pinned) | ❌ (AOT model) | ✅ QNN v2 FFI (44 slots) | n/a (QNN graphs are AOT) | ⚠️ CPU provider validated; HTP needs device | ❌ | ❌ |
| **WebGPU**         | ✅ host-bound adapter  | ❌ (async, host-owned) | n/a             | n/a (host owns device)      | ✅ binding tests in headless Chrome (CI) | ❌        | ❌                 |
| **TPU (PJRT)**     | ✅ PJRT C-API client/compile/execute † | ❌ | n/a              | n/a (StableHLO/HLO AOT)     | ❌ needs TPU VM / PJRT plugin | ❌                   | ❌                 |
| **AWS Neuron**     | ✅ `libnrt` probe + NEFF load/execute † | ❌ | n/a             | n/a (NEFF is AOT)           | ❌ ABI-verified; needs trn/inf | ❌                 | ❌                 |
| **Core ML**        | ✅ device list (CPU / GPU / Neural Engine + cores) + `.mlmodelc` compile / load / predict | ❌ (AOT model) | n/a | n/a (models are AOT) | ✅ CPU + GPU on the macOS CI runner; ANE needs an Apple device | ❌ | ❌ |
| **NNAPI**          | ✅ device list + raw model / compile / execute (header-pinned) | ❌ (AOT graph) | n/a | n/a (NNAPI compiles graphs) | ✅ Android 16 emulator; NPU needs a phone | ❌ | ❌ |
| **FPGA**           | ⚠️ XRT `xclProbe`      | ❌ (AOT bitstream) | n/a                 | n/a (bitstream is AOT)      | ❌ needs XRT + card            | ❌                   | ❌                 |

✅ = shipped and exercised against a real device (or the closest equivalent)
⚠️ = scaffold compiles and registers; does device enumeration / probe only
⏳ = present in code, work pending, or can't run on this host
❌ = not present, or not meaningful for this backend's model
n/a = not meaningful for this backend

## Cross-vendor compute

The one addition since the last revision of this doc. `ComputeDevice`
(`ironaccelerator-core/src/compute.rs`) is a single compute-submission trait —
`device_buffer` / `upload` / `pipeline` / `dispatch` / `download` — implemented
by **five** backends: Vulkan, D3D12, OpenGL, Metal, and Level Zero. A routine
written against `C: ComputeDevice` runs unchanged on any of them; only the
shader bytecode differs (SPIR-V / DXIL / GLSL / `.metallib`), because there is
no translation layer — each backend ingests exactly what its driver consumes.

The trait uses associated `Buffer` / `Pipeline` / `Error` types, so it is
zero-cost (no boxing, no vtable) and `no_std`-clean; it is deliberately not
`dyn`-safe. It carries only threadgroup *counts*, so the Metal and Level Zero
impls — which set group size at dispatch rather than in the shader — assume a
1-D group of 64 and expose a native call taking an explicit size for other
geometries.

Verified live on Vulkan (2× RTX 3090 Ti + AMD iGPU), D3D12 (same 3 adapters +
WARP), and OpenGL (WGL 4.3 context) — one generic doubling routine, byte-checked
readback. Metal and Level Zero implement the trait and compile-check (Metal
cross-checked for `aarch64-apple-darwin`, Level Zero built natively) but are not
run here: this workspace has no Apple or Intel-GPU host.

**Why WebGPU sits it out:** its `GPUDevice` is owned by the host page and driven
asynchronously from JS (readback is `mapAsync` → a Promise). There is no
synchronous device handle to hang the impl on, and wrapping it would re-introduce
the binding-crate dependency that backend exists to avoid.

## Per-backend detail

### CUDA — reference

The mature backend, and the reason to use the project today. Detailed coverage
in
[`crates/ironaccelerator-cuda/src/cudarc_compat.rs`](../../crates/ironaccelerator-cuda/src/cudarc_compat.rs)
and the [release blog post](../release-blog-post.md).

Drop-in for cudarc 0.19, faster on the host-side hot path (H→D CI-confirmed at
every size, up to ~1.29×; ~2× on plain `DeviceBuf::alloc`; ~70× via the opt-in
`MemPool` recycling allocator). Fifteen vendor libraries plumbed (cuBLAS,
cuBLASLt, cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE, cuTENSOR, NCCL, NVRTC, CUPTI,
NVTX, NVML, NVDEC, NVENC), NVRTC runtime compile with in-memory + on-disk PTX
cache, stream-capture graphs, VMM / green contexts / multicast in `advanced`,
IPC / exportable handles / dma-buf / GPUDirect RDMA in `interop`, managed
memory, P2P attribute matrix, persisting-L2 controls, NVML telemetry and
clock / power / ECC control, and NVDEC / NVENC. 80 test functions: 28 unit
tests plus 52 integration-test functions across eight suites in
`crates/ironaccelerator-cuda/tests`, run live on 2× RTX 3090 Ti. The
`#[ignore]`d live round-trips in `cudarc_compat` run on the `cuda` CI lane.

### D3D12

Status: **enumeration, capability probing, and compute dispatch — all verified
on real hardware.** Implements `ComputeDevice`.

- `crates/ironaccelerator-dx12/src/drv.rs` — hand-written COM vtables for
  `IDXGIFactory1` / `IDXGIAdapter1` / `ID3D12Device`, `libloading` for
  `d3d12.dll` + `dxgi.dll`, adapter walk, `CheckFeatureSupport` probes, and
  `open()` returning an owned `ID3D12Device`.
- `crates/ironaccelerator-dx12/src/compute.rs` — COMPUTE queue, allocator,
  command list, fence, committed buffers in all three heaps, staged
  upload/download with barriers, root signatures, compute pipelines from DXIL,
  descriptor heaps (`DescriptorHeap` with Windows COM `RetVal` ABI for
  `GetCPUDescriptorHandleForHeapStart` / `GetGPUDescriptorHandleForHeapStart`),
  async submission (`dispatch_async` / `FenceTicket` / `wait`), and a
  size-class recycling `MemPool`.
- Verified against 2× RTX 3090 Ti + an AMD integrated part: 3 adapters, matching
  `Win32_VideoController` exactly in count and order; async dispatch doubling
  1024 floats on each, shader-visible CBV/SRV/UAV + sampler descriptor heaps,
  and `MemPool` VA recycling all verified live.

**Missing for full parity with CUDA:** a cudarc-shaped surface (D3D12 targets
the `ComputeDevice` surface instead).

### Vulkan

Status: **driver substrate + compute dispatch, cross-vendor, live-tested.**
Implements `ComputeDevice`.

- `crates/ironaccelerator-vulkan/src/drv.rs` — physical-device enumeration,
  queue-family probe, compute-capability surfacing (subgroup size, FP16/INT8).
- `crates/ironaccelerator-vulkan/src/compute.rs` — `Context`, `Buffer`,
  `ComputePipeline`, and size-class recycling `MemPool`: load a SPIR-V module
  and dispatch a compute shader.
- `tests/dispatch.rs` and `compute::tests` verify the generic `ComputeDevice`
  round-trip and `MemPool` `VkBuffer` recycling on the host's real Vulkan ICDs
  (3 devices).

**Removed for scope (2.0.0):** `src/kernels.rs` (shipped SAXPY/GEMM source) and
`src/shader.rs` (WGSL → SPIR-V via `naga`). Shader source and translation are
toolchain concerns, not driver ones; Vulkan ingests SPIR-V, so the backend takes
SPIR-V.

**Missing for full parity with CUDA:** a thinner cudarc-style facade (Vulkan
targets the `ComputeDevice` surface instead).

### OpenGL

Status: **legacy/embedded compute fallback, live-tested.** Implements
`ComputeDevice`.

- `crates/ironaccelerator-opengl/src/{drv,compute}.rs` — GL 4.3+ compute-shader
  context, buffers, and dispatch. GLSL source is handed straight to the driver,
  so this is the one `ComputeDevice` backend with a built-in runtime compile.
- `tests/live_compute.rs` runs the generic round-trip on a WGL 4.3 context.
- Lost its `kernels.rs` in the same 2.0.0 scope-cleanup pass as Vulkan.

### Metal

Status: **compute dispatch implemented; can't run live here.** Implements
`ComputeDevice`. (Previously listed as "scaffold only" — that is stale.)

- `crates/ironaccelerator-metal/src/{backend,drv,compute}.rs` — device
  enumeration and a `Context` implementing the trait: `upload` / `download` as a
  shared-storage `memcpy`, `pipeline` from a compiled `.metallib`, `dispatch`
  via a command buffer. Bindings behind `cfg(target_vendor = "apple")` on
  `objc2` + `metal-rs`.
- `dispatch_sized` takes an explicit threadgroup size for non-64-wide geometries.
- `tests/dispatch.rs` compiles an MSL kernel with `xcrun` and runs the trait
  round-trip — gated to `target_vendor = "apple"`, so it reports zero tests on
  the Windows dev box and runs on an actual Mac.
- **Validated on CI, for free.** GitHub's `macos-latest` runners are real Macs
  with a Metal GPU, so the dedicated `metal / live (macOS GPU)` CI job runs the
  round-trip on an actual device — Metal is the one non-CUDA backend whose live
  path GitHub-hosted CI can exercise at no cost. See
  [`CI-HARDWARE.md`](CI-HARDWARE.md).

**Removed for scope:** the MPS-backed GEMM (workload-level, belongs above the
driver line).

**Missing for full parity with CUDA:** a cudarc-shaped surface (`MTLHeap`-backed
`MemPool` now lives in `crates/ironaccelerator-metal/src/pool.rs`, and live-GPU
validation is covered by the macOS CI job above).

### Level Zero

Status: **compute dispatch implemented; can't run live here.** Implements
`ComputeDevice`. (Newly added since the last revision of this doc.)

- `crates/ironaccelerator-levelzero/src/{drv,compute}.rs` — `ze_loader` probe,
  device enumeration, `zeDeviceGetCommandQueueGroupProperties` COMPUTE
  queue-group selection, USM `MemPool`, and a `Context` implementing the trait
  (all FFI constants and struct layouts pinned against `ze_api.h`). Consumes
  OpenCL/SYCL-flavored (`Kernel`-model) SPIR-V — pointer args, not Vulkan's
  `GLCompute` model — so the two are not interchangeable.
- `Kernel::set_group_size` + `Context::launch` take an explicit group size.
- `tests/dispatch.rs` runs the round-trip when a device *and* an
  `IA_LEVELZERO_SHADER` SPIR-V binary are present; skips cleanly otherwise
  (every host without Intel compute, this CI included).

**Missing for full parity with CUDA:** live-GPU validation (needs an Intel
Arc/Flex/PVC GPU or Meteor Lake NPU).

### ROCm

Status: **HIP runtime, HIPRTC and hipBLAS validated on real AMD hardware;
hipBLASLt and MIOpen not yet.** Does *not* implement
`ComputeDevice` — it targets the full CUDA-shaped stack instead.

- `crates/ironaccelerator-rocm/src/drv.rs` — `Device`, `Stream` (with
  `Priority`), `Event`, `DeviceBuf` / `DeviceView` / `DeviceViewMut`, `Module`,
  `Function` (with typed tuple `LaunchArgs`), `launch_raw`. Same fast-path
  posture as CUDA: `AtomicPtr<HipFns>` hot-path cache, per-handle cached
  `&'static HipFns`, cold-error path, `#[inline]` on every wrapped op.
- `crates/ironaccelerator-rocm/src/hip_compat.rs` — `cudarc_compat`-shaped
  drop-in surface (`HipDevice` / `HipSlice` / `HipStream` / `HipStreamExt` /
  `LaunchAsync` / `compile_hip` / `CodeObject`).
- `crates/ironaccelerator-rocm/src/blas.rs` — race-free hipBLASLt + classic
  hipBLAS handle caches, full `MatmulDesc` / `MatrixLayout` attribute setters,
  multi-algorithm `heuristics`, and `matmul` / `sgemm` / `dgemm` / `gemm_ex`.
- `crates/ironaccelerator-rocm/src/miopen.rs` — race-free MIOpen handle cache +
  `TensorDesc`, `ConvolutionDesc`, `ActivationDesc`.
- `crates/ironaccelerator-rocm-sys` — header-pinned ROCm FFI + dynamic loaders
  (`hip`, `hipblas`, `hipblaslt`, `hiprtc`, `miopen`, `rccl`).

**Live-validated** on an AMD Radeon iGPU (gfx1036, RDNA2, Windows 11, HIP
runtime from the display driver) by `tests/rocm_runtime.rs`: device
enumeration and attribute queries (warp 32, arch 10.3, 2200 MHz, 64 KiB LDS —
the 3.0.1 `HipDeviceAttribute` fix confirmed on hardware), `hipMemGetInfo`,
allocation, H2D / D2H / D2D copies, memset, streams, timing events, and the
`MemPool` round trip with block reuse. With the HIP SDK 7.2 installed, also
`tests/rocm_smoke.rs` (HIPRTC compile → module load → launch → cache
identity), `tests/rocm_blas.rs` (hipBLAS `sgemm`, `dgemm` and `gemm_ex`,
each equal to a CPU reference) and `tests/rocm_compat.rs` (the `hip_compat`
surface: `compile_hip`, module load, typed-tuple launches with buffers,
views and scalars, cross-stream `join`).

**Depth landed (compiles clean, header-pinned & unit-tested, † not yet
live-tested):**
- hipBLASLt `matmul` — `rocm_blas` covers it but skips on gfx1036, for which
  hipBLASLt ships no kernels.
- MIOpen handle and descriptor paths — the Windows HIP SDK has no MIOpen.

`ironaccelerator_rocm::pool` — the three-tier `MemPool` (lock-free per-thread
front cache → shared `parking_lot::Mutex` back cache → `hipMallocAsync`) — is
live-validated above.

**Still missing for full parity with CUDA:**
- **hipBLASLt and MIOpen on a live device** — an RDNA3+ or Instinct GPU
  under Linux ROCm; and tune `MemPool` bucket sizing on a discrete GPU.

**Validation path is wired.** `crates/ironaccelerator-rocm/tests/rocm_smoke.rs`
drives the whole depth path end-to-end — HIPRTC compile → module load → kernel
launch → `MemPool` round-trip → cache-identity check — skipping cleanly when no
HIP device is present. The `hardware.yml` workflow's `rocm` lane runs it on a
self-hosted AMD runner (see [`CI-HARDWARE.md`](CI-HARDWARE.md)). Green there is
what promotes the `†` rows above to validated. It skips when no HIP device is
present, and also when HIPRTC is not installed; `rocm_runtime.rs` covers the
compiler-free paths on such hosts.

This is the backend closest to a second production target: the driver substrate
is present, runtime compile and a recycling allocator now exist in code with an
end-to-end test ready, and the remaining gap is a compat surface plus **an AMD
runner in CI to validate and tune**.

### Qualcomm (QNN)

Status: **AOT graph substrate scaffold; no live device here.** Does not
implement `ComputeDevice` (QNN is an ahead-of-time graph model, not a
shader-dispatch one).

- `crates/ironaccelerator-qnn/src/drv.rs` — `Backend`, `Device`, `Context`
  (`new`, `new_without_device` for null-device providers such as QNN CPU,
  `from_binary`, `to_binary`, `save_to_file`, `load_from_file`), `Graph`
  (`new`, `retrieve`, `add_node_raw`, `finalize`, `execute_raw`), and
  `OpConfigBuilder`, backed by `IRON_QNN_LIBDIR` / `libloading`.
- `crates/ironaccelerator-qnn-sys` — header-pinned QNN v2.x FFI (44 table
  slots, `QnnOpConfig` by-value ABI, `QNN_GET_ERROR_CODE` masking), validated
  against Microsoft's Windows QNN 2.22.10 CPU provider and QAIRT 2.40.0 /
  2.51.0 headers.

Per the [no-Huawei / Chinese-vendor rule](../../README.md) and the scope rule,
QNN stays at the driver-substrate layer — no graph optimizer, no quantization
recipes.

**Missing:** live Hexagon HTP execution (needs a Snapdragon / Hexagon HDK
device).

### WebGPU

Status: **browser/WASM host-bound adapter only.** Intentionally not on the
`ComputeDevice` trait (see [Cross-vendor compute](#cross-vendor-compute)).

Host-bound, zero native dependencies — D3D12 now covers the Windows gap the old
`wgpu`-based native path had been reaching for. `tests/wasm_binding.rs` runs in
headless Chrome in CI (`wasm-bindgen-test-runner`) and covers the host-binding
surface; the `navigator.gpu` negotiation stays with the host by design.

### TPU (PJRT) / AWS Neuron

Both stay at the probe/enumerate layer until there's a concrete consumer to
drive the work — and both target AOT compiled artifacts (PJRT plugin, NEFF), so
neither fits the `ComputeDevice` shader-dispatch model.

- **TPU** — `crates/ironaccelerator-tpu/src/{drv,pjrt}.rs`: probes
  `IRON_PJRT_PLUGIN` and standard Cloud TPU VM / GKE PJRT plugin paths, reads
  `TPU_*` topology for lightweight enumeration, and binds OpenXLA's `PJRT_Api`
  C-API table (`Client`, `devices`, `compile` for StableHLO/HLO, `Buffer`,
  `LoadedExecutable::execute`, plus `stablehlo_add_one_f32` and
  `tests/pjrt_roundtrip.rs`), pinned by `tests/header_values.rs`. Needs a TPU
  VM or PJRT plugin for live execution.
- **Neuron** — `crates/ironaccelerator-neuron/src/{drv,runtime}.rs`: `libnrt`
  loader (`nrt_init`, core count, `NrtVersion`, generation detection) plus
  `runtime::Model` NEFF load/execute over `nrt_load` / `nrt_execute` with
  `TensorSet` I/O, ABI-verified against AWS Neuron runtime 2.9.64.0 and
  2.20.22.0 packages and documented for Trn2 FP8 in `docs/backends/neuron.md`.
  Needs a trn/inf instance for live execution.

### Core ML (Apple Neural Engine)

Status: **device list and model execution run on GitHub's macOS runner
(CPU and GPU); Neural Engine not yet run.** Does not implement `ComputeDevice` (Core ML runs AOT models).

- `crates/ironaccelerator-coreml/src/{model,imp,backend}.rs` — the compute
  devices Core ML can use (`+[MLModel availableComputeDevices]`, macOS 14 /
  iOS 17), with the Neural Engine's core count; `compile_model`
  (`.mlmodel` / `.mlpackage` → `.mlmodelc`); `Model::load` with a
  `ComputeUnits` set; the model's input / output signature; and `predict`
  over row-major multi-array bytes. Bound through `objc2-core-ml`'s
  generated bindings, so clippy for `aarch64-apple-darwin` / `-ios` checks
  every selector and type.
- The Neural Engine is reported here, not by Metal: Metal descriptors no
  longer carry `CapabilityFlags::ANE`, which they claimed before 3.3.0
  without probing for it.
- `tests/coreml_live.rs` runs in the `metal-live` CI job against a model CI
  builds with coremltools (`y = x + x`). On GitHub's macOS VM, Core ML
  reports a GPU and a CPU and no Neural Engine; the model compiles, loads
  and returns the right values under all four `ComputeUnits` sets. ANE
  placement needs an iPhone, iPad or bare-metal Mac.

See [`coreml.md`](coreml.md).

### NNAPI (Android NPUs)

Status: **device list and raw graph execution implemented and run on the
Android emulator.** Does not implement `ComputeDevice`.

- `crates/ironaccelerator-nnapi/src/{sys,drv,backend}.rs` — `libneuralnetworks.so`
  loaded at run time (API 29+ required, API 30–31 functions optional);
  device list (name, version, type, feature level); `Model` /
  `Compilation` / `Execution` over the raw operand + `OperationCode` API,
  including compilation for an explicit device set and
  `getSupportedOperationsForDevices`.
- `tests/header_values.rs` pins all 106 operation codes, the other code
  enums and the `ANeuralNetworksOperandType` layout to NDK r27c.
- `tests/nnapi_live.rs` passes on the Android 16 x86_64 emulator: four
  devices at feature level 8, an `ADD` graph correct on the three that
  support it. The emulator's drivers are CPU samples; a real NPU (Samsung
  Exynos, Google Tensor, Qualcomm) needs a phone.

This is the route to the Samsung Exynos NPU, which has no public native C
API. See [`nnapi.md`](nnapi.md) and [`mobile.md`](mobile.md).

### FPGA (XRT)

Status: **probe/enumerate scaffold.** Does not implement `ComputeDevice`.

- `crates/ironaccelerator-fpga/src/drv.rs` — `libloading` probe of `libxrt_core`
  and a call to the stable C enumerator `xclProbe`, returning the count of
  XRT-visible devices. Compiles on any host; a machine without XRT reports zero.
- `crates/ironaccelerator-fpga/src/backend.rs` — one `DeviceDescriptor` per XRT
  device, vendor `Amd` (Xilinx/Alveo/Versal), capability reported as **empty**:
  an FPGA's numeric support is defined by the loaded bitstream, not the silicon,
  so advertising fixed flags would be fiction.

FPGA is structurally probe-only for the same reason TPU/Neuron are: kernels are
**pre-synthesised bitstreams** (`.xclbin`), built offline by Vitis, so there is
no runtime-compile driver path. The execution model (load a bitstream, bind
memory banks, run compute units) is a workload concern above the driver line.
Needs XRT installed and a card to go further.

## What "full hardware support" honestly requires

For a non-CUDA backend to reach CUDA-equivalent parity:

1. Runtime kernel-compile primitive where applicable: HIPRTC for ROCm;
   `metal::Library::newLibraryWithSource` for Metal; AOT-only for QNN / TPU /
   Neuron. Vulkan, D3D12, and Level Zero take pre-compiled bytecode by design —
   translating shader source is a toolchain job, not a driver one; OpenGL is the
   exception, since GL drivers compile GLSL themselves.
2. cudarc-shaped compatibility surface — same `Device`/`Slice`/`Stream` shapes
   and method names, so downstream code can portably target the right backend at
   compile time.
3. `MemPool` equivalent — the same three-tier design that gave CUDA the ~70×
   alloc/free win.
4. Live-GPU tests against a real device.
5. Reference benchmark vs the closest established Rust wrapper (hipBLAS-rs for
   ROCm, metal-rs for Metal, ash/wgpu for Vulkan).

That is months of dedicated work per backend, and most of it needs the target
hardware in the loop. The Windows + NVIDIA box that drove the CUDA optimization
sprint can't validate ROCm/Metal/QNN/Level Zero. ROCm and Vulkan are the most
tractable here (ROCm via dual-boot or a remote AMD box; Vulkan via the NVIDIA
Vulkan ICD already present, and already dispatching). Metal, Level Zero, and QNN
fundamentally need their target hardware.

## Summary

Use CUDA today — it's the production backend. Five backends (Vulkan, D3D12,
OpenGL, Metal, Level Zero) share the unified `ComputeDevice` compute-
submission trait; Vulkan, D3D12, OpenGL and Metal have run it on real
hardware. ROCm has the full driver substrate, `hip_compat` and the three-tier
`MemPool`, live on an AMD iGPU except hipBLASLt and MIOpen. QNN is an
AOT-graph substrate validated on its CPU provider; NNAPI runs on the Android
emulator; Core ML runs on the macOS CI runner's CPU and GPU; WebGPU is browser-bound; TPU and
Neuron have untested execute paths. Every backend loads its vendor runtime via
`libloading` at first use, so the workspace builds on any host and surfaces
missing runtimes as typed `NotAvailable` errors rather than link failures.
