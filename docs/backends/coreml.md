# Core ML backend

Crate: `ironaccelerator-coreml`. The Apple Neural Engine (ANE), plus the CPU
and GPU, through Core ML — the only public interface to the ANE.

## Build time

Apple targets link the system `CoreML.framework` (part of every macOS and
iOS install) through `objc2-core-ml`, the generated bindings from the same
`objc2` family the Metal crate uses. No SDK beyond Xcode's. On other targets
the crate compiles to stubs that report Core ML unavailable.

## Runtime

- macOS **14+** or iOS **17+** for the device list
  (`+[MLModel availableComputeDevices]`). On older releases
  `is_available()` is `false` and the list is empty.
- `ArrayDType::I8` multi-arrays need macOS 15 / iOS 18.

## Capabilities

- `compute_devices()` — the CPU, GPU and Neural Engine Core ML can use,
  with the Neural Engine's core count (`totalCoreCount`). The `Backend`
  impl reports one descriptor per device; only the Neural Engine carries
  `CapabilityFlags::ANE`.
- `compile_model(path)` — `.mlmodel` / `.mlpackage` → `.mlmodelc`
  (`+[MLModel compileModelAtURL:error:]`).
- `Model::load(path, ComputeUnits)` — load a `.mlmodelc` allowed to run on
  `CpuOnly`, `CpuAndGpu`, `CpuAndNeuralEngine` or `All`. Core ML partitions
  the model across the allowed units; it does not report which unit ran
  what.
- `Model::inputs()` / `outputs()` — the model's signature (name, feature
  type, multi-array element type and shape).
- `Model::predict(&[MultiArrayRef])` — copy row-major bytes into
  `MLMultiArray`s, run `predictionFromFeatures:error:`, copy multi-array
  outputs back out row-major (honouring whatever strides Core ML chose).

Models are ahead-of-time artifacts, as with Neuron NEFFs and QNN context
binaries. Producing one (coremltools, Create ML) happens upstream; this crate
writes no layers or kernels.

`Model` is `!Send`: Core ML documents prediction on one `MLModel` as safe
from one thread at a time. Load one per thread.

## Validation

| Test | Needs | Status |
| --- | --- | --- |
| Unit tests (enum values vs the Core ML headers, stride handling, input validation, descriptors) | any host | Pass |
| `cargo clippy --target aarch64-apple-darwin` / `aarch64-apple-ios` | any host | Clean; every Objective-C call is a generated binding, so this checks selectors and types |
| `tests/coreml_live.rs` — device list vs `Backend`, then compile → load → predict `y = x + x` on all four compute-unit sets | macOS 14+ | Passes in the `metal-live` CI job on GitHub's macOS runner (model built there with coremltools): devices GPU + CPU, `y` correct under `CpuOnly`, `CpuAndGpu`, `CpuAndNeuralEngine` and `All` |

GitHub's macOS runner is a virtual machine and exposes no Neural Engine, so
`CpuAndNeuralEngine` and `All` fall back to the CPU and GPU there. An iPhone,
iPad or bare-metal Mac is needed to confirm ANE placement.
