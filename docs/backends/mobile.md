# Mobile SoCs

Which backends reach the GPU and NPU of each mobile SoC family, and what has
been checked.

| SoC | OS | GPU | NPU |
| --- | --- | --- | --- |
| Apple A / M series | iOS 17+, macOS 14+ | `metal` | `coreml` (Neural Engine) |
| Samsung Exynos (Xclipse GPU, AMD RDNA-based) | Android 10+ | `vulkan` | `nnapi` |
| Samsung Exynos (Mali GPU) | Android 10+ | `vulkan` | `nnapi` |
| Qualcomm Snapdragon (incl. Snapdragon Galaxy models) | Android 10+, Windows on Arm | `vulkan` (Adreno) | `qnn` (Hexagon) or `nnapi` |
| Google Tensor | Android 10+ | `vulkan` | `nnapi` (Tensor TPU) |

## GPUs

Mobile GPUs go through the existing Vulkan and Metal backends; nothing
mobile-specific is needed at the driver line.

- **Vendor identification.** Vulkan reports Arm as `0x13B5`, Samsung
  (Xclipse) as `0x144D`, Qualcomm as `0x5143`, Apple as `0x106B`; these map
  to `Vendor::Arm`, `Vendor::Samsung`, `Vendor::Qualcomm` and
  `Vendor::Apple`. OpenGL ES drivers report `ARM`, `Samsung Electronics …`
  and `Qualcomm` as `GL_VENDOR`, matched the same way. Integrated GPUs are
  `ComputeTier::Mobile`.
- **Vulkan version.** The compute path needs no Vulkan 1.2+ features, so it
  runs on the Vulkan 1.1 drivers older phones ship. `ash` loads
  `libvulkan.so` on Android.
- **Not checked:** the Xclipse vendor ID comes from Samsung's PCI-SIG
  assignment, not a device dump. A `vulkaninfo` from an Exynos phone would
  confirm it.

## NPUs

- **Apple Neural Engine** — `coreml`. See [`coreml.md`](coreml.md).
- **Samsung Exynos NPU, Google Tensor TPU** — `nnapi`. See
  [`nnapi.md`](nnapi.md).
- **Qualcomm Hexagon** — `qnn` (vendor SDK) or `nnapi`. See
  [`qnn.md`](qnn.md).

## Build checks

CI's `mobile` job runs `clippy -D warnings`, on every push, for:

- `aarch64-apple-ios`: core, Metal, Core ML, Vulkan, and the facade with
  `metal,coreml,vulkan`;
- `aarch64-linux-android`: core, Vulkan, OpenGL, QNN, NNAPI, and the facade
  with `vulkan,opengl,qnn,nnapi`;
- `aarch64-unknown-linux-gnu`: the whole workspace.

The aarch64 Linux check exists because `c_char` is unsigned there and on
Android. The CUDA crate passed `*mut i8` where the driver takes `*mut
c_char`, so it did not compile for Jetson or Grace hosts until 3.3.0.

## What has run

| Path | Where | Result |
| --- | --- | --- |
| NNAPI device list + `ADD` graph | Android 16 emulator (x86_64) | Pass |
| Core ML device list + model compile / load / predict | GitHub macOS runner (VM; GPU + CPU, no Neural Engine) | Pass |
| Vulkan / Metal compute on a phone GPU | — | Not yet run; needs a device |
| Neural Engine / Exynos NPU placement | — | Not yet run; needs a device |
