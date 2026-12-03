# Metal backend

Crate: `ironaccelerator-metal`.

## Build time

Apple Silicon or Intel Mac, or an iOS target. Links the system
`Metal.framework` via the `metal` crate (`objc2`). No extra SDK.

## Runtime

- macOS **14+** (Sonoma) or iOS **17+**.

## Capabilities

- Device enumeration with GPU-family capability bits and compute tier.
- `ComputeDevice` submission (`compute::Context`): buffers, `.metallib`
  pipelines, dispatch. Bring your own `.metallib`; Metal Shading Language
  compiles offline.
- `MTLHeap`-backed `pool::MemPool`.

The Apple Neural Engine is not a Metal device. The Core ML backend
([`coreml.md`](coreml.md)) reports it and runs models on it; Metal
descriptors do not carry `CapabilityFlags::ANE`.
