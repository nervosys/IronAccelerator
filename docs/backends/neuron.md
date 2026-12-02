# AWS Neuron backend

Crate: `ironaccelerator-neuron`. AWS Trainium / Inferentia via the
Neuron Runtime (`libnrt`).

## Build time

No SDK — `libnrt.so` is loaded at run time.

## Runtime

- EC2 instance types: `inf1`, `inf2`, `trn1`, `trn1n`, `trn2`.
- Neuron SDK **2.x** installed on the instance.
- `libnrt.so` on the library search path.
- `nrt_init()` called on first use.

## Capabilities

- NeuronCore count + Neuron runtime version.
- Generation detection (Inf1 / Trn1 / Trn2) with FP8 flag on Trn1/Trn2
  and INT4 on Trn2.
- NEFF-binary load (`nrt_load`) + tensor I/O execute (`nrt_execute`)
  via `ironaccelerator_neuron::runtime::{Model, TensorSet}`.

## Trainium2 (Trn2) FP8 path

Trainium2 (`trn2.48xlarge` / NeuronCore-v3) executes **FP8** (`float8_e4m3fn`
and `float8_e5m2`) and **INT4** matmuls natively in hardware, compiled
ahead-of-time into NEFF binaries by `neuronx-cc`:

1. **Capability discovery.** Set `NEURON_INSTANCE_TYPE=trn2.48xlarge` (set
   automatically on AWS DLAMI / Neuron containers). `drv::detect_generation()`
   resolves `NeuronGen::Trn2`, and `NeuronBackend::capabilities` advertises
   `FP32 | FP16 | BF16 | FP8 | INT8 | INT4`.
2. **AOT NEFF compilation.** FP8 quantization, stochastic rounding, and scale
   placement are baked into the NEFF by the Neuron compiler (outside
   IronAccelerator's driver-line scope):
   ```sh
   neuronx-cc compile model.hlo \
     --target=trn2 \
     --auto-cast=none \
     --model-type=transformer \
     -o model_fp8.neff
   ```
   Use `--auto-cast=matmult --auto-cast-type=fp8_e4m3` (or explicit FP8 ops in
   StableHLO/PyTorch-NeuronX) when targeting FP8 tensor engines.
3. **Runtime load & execute.** Load the compiled NEFF onto a logical
   NeuronCore range with `runtime::Model::load(&neff_bytes, vnc, vnc_count)`
   and pass host/device `nrt_tensor_t` handles bound into `TensorSet`s to
   `Model::execute(&inputs, &outputs)`. The runtime `libnrt` ABI is identical
   for BF16, FP8, and INT4 NEFFs; element format metadata lives inside the
   NEFF and tensor descriptors.

## Compatibility validation

The x86-64 AWS Runtime packages **2.9.64.0** and **2.20.22.0** match the Rust
bindings for the checked status and framework values, and both export all
nine functions the crate loads. The C function signatures match in both
archives. The 2.20.22.0 header also confirms the 224-byte version structure.
The 2.9.64.0 header declares an opaque version type. Its
`nrt_get_version` implementation writes the same field offsets into a
buffer of the size passed by the Rust loader. Model execution on Trainium
or Inferentia remains unverified. [AWS Neuron runtime package archive](https://apt.repos.neuron.amazonaws.com/dists/jammy/main/binary-amd64/Packages.gz)
