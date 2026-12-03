# ROCm backend

Crate: `ironaccelerator-rocm` (+ `ironaccelerator-rocm-sys`).

## Build time

No link-time dependency. Every ROCm library is loaded lazily at first use;
a missing library surfaces as `NotAvailable`, never a build or link error.

## Runtime

Two layers, from different installers:

| Layer | Libraries | Comes with |
| --- | --- | --- |
| HIP runtime | `libamdhip64.so` / `amdhip64_6.dll` | Linux: ROCm. Windows: the AMD display driver (Adrenalin / PRO), in `System32` |
| Compiler + libraries | HIPRTC (`libhiprtc.so` / `hiprtc*.dll`), hipBLAS, hipBLASLt, MIOpen; RCCL (Linux) | Linux: ROCm. Windows: the HIP SDK |

So on Windows, any AMD GPU with a current driver — including integrated
Radeon graphics — runs the device, memory, stream, event and `MemPool`
paths with nothing else installed. Runtime kernel compilation and the vendor
libraries additionally need the HIP SDK.

### Where libraries are found

For each library the loader tries, in order:

1. `IRON_ROCM_LIBDIR`, if set;
2. the system loader search (`PATH`, `LD_LIBRARY_PATH`, `ld.so.cache`,
   `System32`) — so the HIP runtime comes from the installed driver;
3. `bin/` and `lib/` under `HIP_PATH` and `ROCM_PATH`, which the HIP SDK and
   ROCm installers set but do not always add to the loader path;
4. the newest version-stamped DLL in those directories (`hiprtc0605.dll`
   also finds a newer `hiprtc0607.dll`).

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
| `tests/rocm_smoke.rs` — HIPRTC compile, module load, launch, cache identity | HIP runtime + HIPRTC | Not yet run on hardware |
| hipBLAS / hipBLASLt / MIOpen | HIP SDK / ROCm | Header-pinned; not yet run on hardware |

Both live tests are gated on a HIP device and `IRON_RUN_GPU_TESTS=1`, and
`rocm_smoke` also skips when HIPRTC is not installed.

```sh
IRON_RUN_GPU_TESTS=1 cargo test -p ironaccelerator-rocm -- --nocapture
```
