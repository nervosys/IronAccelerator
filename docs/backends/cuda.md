# CUDA backend

Crate: `ironaccelerator-cuda` (+ `ironaccelerator-cuda-sys`).

## Build time

No link-time dependency on the CUDA Toolkit. The crate builds on any
host. You do need the CUDA **runtime** at run time (see below).

## Runtime

- NVIDIA driver **≥ 535** (CUDA 12.x).
- CUDA Toolkit **12.5+** recommended for FP8 grouped-GEMM (and required
  for the MoE grouped-GEMM path once it lands in 1.1).
- Libraries loaded lazily: `nvcuda.dll` / `libcuda.so.1`,
  `cudart`, `cublas`, `cublasLt`, `cudnn`, `cusolver`, `cusparse`,
  `cufft`, `curand`, `cutensor`, `nccl`, `nvrtc`.
- First `cuda::register` call calls `cuInit(0)` and caches handles
  per-device-ordinal.

## Capabilities

Driver substrate only — no kernels, recipes or workload code.

- Driver API: devices, streams, events, buffers (stream-ordered, explicit
  pools, or plain `cuMemAlloc`), modules, launches, graphs, VMM, green
  contexts, multicast, conditional graph nodes.
- Vendor libraries: cuBLAS / cuBLASLt, cuDNN v9 backend graph, cuFFT, cuRAND,
  cuSOLVER, cuSPARSE, cuTENSOR, NCCL, NVRTC, NVTX, CUPTI.
- Interop: CUDA IPC, exportable VMM handles (POSIX fd / Win32 NT handle /
  fabric), dma-buf export, GPUDirect RDMA write flush, pointer attributes.
- Memory: managed (unified) memory with advise / prefetch; persisting-L2
  carve-out and per-stream access-policy windows; P2P attribute matrix.
- Management: NVML telemetry (thermals, power, clocks, PCIe, NVLink, ECC, P2P
  status, processes) and privileged clock / power / ECC / mode control.
- Video: NVDEC and NVENC hardware engines (capabilities, decode, encode).

See [`NVDRIVER_PARITY.md`](NVDRIVER_PARITY.md) for how these map onto the
capabilities of the `nvdriver` kernel-driver project.
