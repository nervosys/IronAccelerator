# QNN (Qualcomm Hexagon NPU) backend

Crate: `ironaccelerator-qnn` (+ `ironaccelerator-qnn-sys`).

## Build time

Clean-room FFI over QNN SDK headers; no SDK needed at build.

## Runtime

- Qualcomm QNN SDK **2.22+** installed on device.
- Loads a backend provider `.so`:
  - `libQnnCpu.so` — reference CPU.
  - `libQnnGpu.so` — Adreno GPU.
  - `libQnnDsp.so` — Hexagon DSP.
  - `libQnnHtp.so` — Hexagon HTP (NPU, fastest).
- Set `IRON_QNN_LIBDIR` to the directory containing the backend library if
  it is outside the system library search path.

## Capabilities

- Backend → Device → Context → Graph object lifecycle.
- Compiled-graph serialise + rehydrate (`Context::to_binary`,
  `Context::from_binary`, `Context::save_to_file`, `Context::load_from_file`,
  `Graph::retrieve`) with `tests/context_roundtrip.rs`.
- `Context::new_without_device` / `from_binary_without_device` support
  providers (such as QNN CPU) that reject explicit `QnnDevice_create`.
- End-to-end `Graph::execute` needs a Hexagon HDK box for CI.

## Compatibility validation

The x86-64 Windows CPU provider from QNN **2.22.10** (core API **2.15.0**)
passed backend creation, version queries, context creation and release, and
graph creation through the Rust bindings. The CPU provider reports explicit
device creation as unsupported, so the context test passed a null device
handle through the low-level bindings. HTP execution remains unverified on
hardware. [Microsoft's QNN redistributable](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.QNN/1.18.1)

C ABI checks against QAIRT **2.40.0** (core API **2.30.0**) matched the
provider header layout, all 44 bound table offsets, typed function signatures,
and by-value operation configuration layout. The Rust layout tests also pin
these against QAIRT **2.51.0** headers (core API **2.40.0**).
[Qualcomm's QAIRT 2.40.0 SDK](https://github.com/qualcomm/qai-appbuilder/blob/main/BUILD.md)
