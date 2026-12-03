# NNAPI backend

Crate: `ironaccelerator-nnapi`. Android's Neural Networks API — the NDK's
vendor-neutral C interface to on-device NPUs and DSPs.

## Why NNAPI

SoC vendors reach Android apps through NNAPI drivers: Samsung for the Exynos
NPU, Google for the Tensor TPU, Qualcomm for Hexagon. Samsung publishes no
native NPU C API that can be bound and checked independently (its Exynos AI
Studio SDK is gated, and LiteRT sits above the driver line), so NNAPI is the
public route to the Exynos NPU. On Snapdragon devices the `qnn` backend is
the vendor-specific alternative.

NNAPI is deprecated as of Android 15. It still ships in Android 16 and still
reaches vendor drivers; Google's replacement (LiteRT) is a model runtime, not
a driver interface.

## Build time

None. `libneuralnetworks.so` is loaded at run time; `IRON_NNAPI_LIBDIR` names
a directory to try first. Off Android the crate builds and reports NNAPI
unavailable.

## Runtime

- Android **10** (API 29) or later; the device-level functions arrived in
  API 29. Functions from API 30–31 (`ANeuralNetworksDevice_wait`,
  `setPriority`, `setTimeout`, `getRuntimeFeatureLevel`) are optional and
  return `MissingSymbol` on older releases.

## Capabilities

- `devices()` — every NNAPI device: name, driver version, type (CPU / GPU /
  accelerator / other) and feature level. The runtime always adds its own
  CPU implementation, `nnapi-reference`. `vendor_from_name` maps the
  driver's chosen name to a `Vendor` where the prefix is recognisable
  (`samsung`, `exynos`, `eden`, `google`, `qti`, `arm`).
- `Model` — `addOperand`, `setOperandValue` (values over 128 bytes are kept
  alive with the model, as NNAPI requires), `addOperation` with any
  `OperationCode`, `identifyInputsAndOutputs`, `relaxComputationFloat32toFloat16`,
  `finish`, and `getSupportedOperationsForDevices`.
- `Compilation` — for NNAPI's choice of devices or an explicit device set;
  preference, priority, timeout, and driver caching.
- `Execution` — inputs and outputs bound to caller buffers, which the
  borrow checker keeps alive until `compute` returns.

NNAPI implements the operations. This crate names the 106 operation codes
from the header and passes the caller's graph through; it adds no operations.

## Validation

| Test | Needs | Status |
| --- | --- | --- |
| `tests/header_values.rs` — every constant (106 operation codes, operand / result / device / preference / priority / fuse codes, feature levels) and the `ANeuralNetworksOperandType` layout | any host | Pass. Values evaluated from NDK r27c (27.2.12479018) |
| `tests/nnapi_live.rs` — device list vs `Backend`; an `ADD` graph through the default compilation and on each device that supports it | Android 10+ | Passes on the Android 16 (API 36) x86_64 emulator: four devices at feature level 8; `ADD` correct on three, and the quantized-only sample driver correctly reports it unsupported |

The emulator exposes only CPU-backed sample drivers. A Samsung, Pixel or
Snapdragon phone is needed to confirm a real NPU.

Run on a device or emulator:

```sh
# NDK linker for the target, e.g. aarch64-linux-android29-clang
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=...
cargo test -p ironaccelerator-nnapi --target aarch64-linux-android --no-run
adb push <test binary> /data/local/tmp/ && adb shell /data/local/tmp/<test binary> --nocapture
```
