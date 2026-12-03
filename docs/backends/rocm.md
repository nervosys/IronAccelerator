# ROCm backend

Crate: `ironaccelerator-rocm` (+ `ironaccelerator-rocm-sys`).

## Build time

No link-time dependency. Every ROCm library is loaded lazily at first use;
a missing library surfaces as `NotAvailable`, never a build or link error.

## Runtime

Two layers, from different installers:

| Layer | Libraries | Comes with |
| --- | --- | --- |
| HIP runtime | `libamdhip64.so` / `amdhip64_*.dll` | Linux: ROCm. Windows: the AMD display driver (`amdhip64_6.dll` in `System32`), and the HIP SDK ships its own (`amdhip64_7.dll` in 7.x) |
| Compiler + libraries | HIPRTC (`libhiprtc.so` / `hiprtc*.dll`), hipBLAS, hipBLASLt; MIOpen and RCCL (Linux) | Linux: ROCm. Windows: the HIP SDK |

So on Windows, any AMD GPU with a current driver — including integrated
Radeon graphics — runs the device, memory, stream, event and `MemPool`
paths with nothing else installed. Runtime kernel compilation and the vendor
libraries additionally need the HIP SDK. The Windows HIP SDK 7.2 does not
include MIOpen.

hipBLASLt ships kernels only for some GPUs. The Windows HIP SDK 7.2 covers
RDNA3 and later (gfx1100–gfx1103, gfx1150, gfx1151, gfx1200, gfx1201); Linux
ROCm also covers Instinct. Elsewhere `heuristic` returns an error and
hipBLASLt logs that it cannot find `TensileLibrary_lazy_<arch>.dat`.

### Where libraries are found

For each library the loader tries, in order:

1. `IRON_ROCM_LIBDIR`, if set;
2. `bin/` and `lib/` under `HIP_PATH` and `ROCM_PATH`, which the HIP SDK and
   ROCm installers set but do not always add to the loader path;
3. the newest version-stamped DLL in those directories (`hiprtc0605.dll`
   also finds a newer `hiprtc0702.dll`);
4. the system loader search (`PATH`, `LD_LIBRARY_PATH`, `ld.so.cache`,
   `System32`).

A configured install wins over the system search so that every library,
the HIP runtime included, comes from one install. The HIP SDK's hipBLAS and
rocBLAS link against the SDK's `amdhip64_7.dll`; if the driver's
`amdhip64_6.dll` were loaded for our own calls instead, the process would
hold two HIP runtimes, and handing a stream from one to the other crashes.
Without `HIP_PATH` / `ROCM_PATH` the driver's runtime is used.

On Windows a library opened from a directory resolves its own dependencies
from that directory too (HIPRTC loads `hiprtc-builtins*.dll` and
`amd_comgr*.dll` from beside itself).

`HIP_VISIBLE_DEVICES` is honoured by the HIP runtime itself.

## Capabilities

- HIP driver wrappers: `Device`, `Stream` (with priority), `Event`,
  `DeviceBuf` and views, `Module`, `Function`, typed launch arguments.
- `pool::MemPool` — three-tier recycling allocator over `hipMallocAsync`.
- `kernel::get_or_compile` — HIPRTC compile with in-memory and on-disk
  code-object caches (`IRON_ROCM_CO_CACHE`, `IRON_ROCM_CO_CACHE_DIR`).
- `hip_compat` — a `cudarc_compat`-shaped surface.
- hipBLAS / hipBLASLt handle caches and matmul descriptors (FP8 on gfx942 /
  MI300 via the FNUZ data types); MIOpen handle and descriptor plumbing.

## Validation

| Test | Needs | Status |
| --- | --- | --- |
| `tests/rocm_runtime.rs` — device and attribute queries, memory, copies, memset, streams, events, `MemPool` | HIP runtime | Passes on a Radeon iGPU (gfx1036, Windows 11, driver HIP runtime) |
| `tests/rocm_smoke.rs` — HIPRTC compile, module load, launch, cache identity | HIP runtime + HIPRTC | Passes on the same iGPU with the HIP SDK 7.2 |
| `tests/rocm_blas.rs` — hipBLAS `sgemm`, `dgemm`, `gemm_ex`; hipBLASLt `matmul`, each against a CPU reference | HIP SDK / ROCm | hipBLAS passes on the same iGPU with the HIP SDK 7.2; hipBLASLt skips there (no gfx1036 kernels) |
| `tests/rocm_compat.rs` — `hip_compat`: device queries, `compile_hip`, module load, typed launches with buffers / views / scalars, cross-stream `join` | HIP runtime + HIPRTC | Passes on the same iGPU with the HIP SDK 7.2 |
| MIOpen | ROCm (Linux) | Header-pinned; not yet run on hardware |

The live tests are gated on a HIP device and `IRON_RUN_GPU_TESTS=1`, and
skip when the library they need is not installed.

```sh
IRON_RUN_GPU_TESTS=1 cargo test -p ironaccelerator-rocm -- --nocapture
```
