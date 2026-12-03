//! Platform-neutral Core ML types. The Apple implementation lives in
//! `imp.rs`; on other targets every entry point reports `Unavailable`.

use core::fmt;
use std::path::{Path, PathBuf};

/// Which compute units a model may run on — `MLComputeUnits`.
///
/// Core ML treats this as a permission set, not a placement: it partitions
/// the model across the allowed units by what each supports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeUnits {
    /// `MLComputeUnitsCPUOnly` (0).
    CpuOnly,
    /// `MLComputeUnitsCPUAndGPU` (1).
    CpuAndGpu,
    /// `MLComputeUnitsAll` (2) — CPU, GPU and Neural Engine.
    All,
    /// `MLComputeUnitsCPUAndNeuralEngine` (3) — keeps the GPU free.
    CpuAndNeuralEngine,
}

impl ComputeUnits {
    /// The `MLComputeUnits` value.
    pub const fn raw(self) -> isize {
        match self {
            ComputeUnits::CpuOnly => 0,
            ComputeUnits::CpuAndGpu => 1,
            ComputeUnits::All => 2,
            ComputeUnits::CpuAndNeuralEngine => 3,
        }
    }
}

/// Kind of a Core ML compute device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeDeviceKind {
    /// `MLCPUComputeDevice`.
    Cpu,
    /// `MLGPUComputeDevice` (wraps an `MTLDevice`).
    Gpu,
    /// `MLNeuralEngineComputeDevice` — the Apple Neural Engine.
    NeuralEngine,
}

/// One compute device Core ML can schedule onto.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeDevice {
    /// What the device is.
    pub kind: ComputeDeviceKind,
    /// `totalCoreCount` for the Neural Engine; `None` for CPU and GPU.
    pub neural_engine_cores: Option<u32>,
}

/// Element type of an `MLMultiArray` — `MLMultiArrayDataType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArrayDType {
    /// `MLMultiArrayDataTypeFloat16` (`0x10000 | 16`).
    F16,
    /// `MLMultiArrayDataTypeFloat32` (`0x10000 | 32`).
    F32,
    /// `MLMultiArrayDataTypeFloat64` (`0x10000 | 64`).
    F64,
    /// `MLMultiArrayDataTypeInt32` (`0x20000 | 32`).
    I32,
    /// `MLMultiArrayDataTypeInt8` (`0x20000 | 8`; macOS 15 / iOS 18).
    I8,
}

impl ArrayDType {
    /// The `MLMultiArrayDataType` value.
    pub const fn raw(self) -> isize {
        match self {
            ArrayDType::F16 => 0x10000 | 16,
            ArrayDType::F32 => 0x10000 | 32,
            ArrayDType::F64 => 0x10000 | 64,
            ArrayDType::I32 => 0x20000 | 32,
            ArrayDType::I8 => 0x20000 | 8,
        }
    }

    /// Inverse of [`raw`](Self::raw); `None` for values this crate does not know.
    pub const fn from_raw(v: isize) -> Option<Self> {
        Some(match v {
            0x10010 => ArrayDType::F16,
            0x10020 => ArrayDType::F32,
            0x10040 => ArrayDType::F64,
            0x20020 => ArrayDType::I32,
            0x20008 => ArrayDType::I8,
            _ => return None,
        })
    }

    /// Bytes per element.
    pub const fn size(self) -> usize {
        match self {
            ArrayDType::I8 => 1,
            ArrayDType::F16 => 2,
            ArrayDType::F32 | ArrayDType::I32 => 4,
            ArrayDType::F64 => 8,
        }
    }
}

/// `MLFeatureType` of a model input or output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeatureKind {
    /// `MLFeatureTypeInt64` (1).
    Int64,
    /// `MLFeatureTypeDouble` (2).
    Double,
    /// `MLFeatureTypeString` (3).
    String,
    /// `MLFeatureTypeImage` (4).
    Image,
    /// `MLFeatureTypeMultiArray` (5) — the only kind [`Model::predict`] passes.
    MultiArray,
    /// `MLFeatureTypeDictionary` (6).
    Dictionary,
    /// `MLFeatureTypeSequence` (7).
    Sequence,
    /// `MLFeatureTypeState` (8).
    State,
    /// Any other value, including `MLFeatureTypeInvalid` (0).
    Other(isize),
}

impl FeatureKind {
    /// Map an `MLFeatureType` value.
    pub const fn from_raw(v: isize) -> Self {
        match v {
            1 => FeatureKind::Int64,
            2 => FeatureKind::Double,
            3 => FeatureKind::String,
            4 => FeatureKind::Image,
            5 => FeatureKind::MultiArray,
            6 => FeatureKind::Dictionary,
            7 => FeatureKind::Sequence,
            8 => FeatureKind::State,
            o => FeatureKind::Other(o),
        }
    }
}

/// One entry of a model's input or output signature (`MLFeatureDescription`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureInfo {
    /// Feature name, as the model declares it.
    pub name: String,
    /// Feature type.
    pub kind: FeatureKind,
    /// For multi-array features: the declared element type (`None` if this
    /// crate does not know it) and shape, from `MLMultiArrayConstraint`.
    pub array: Option<(Option<ArrayDType>, Vec<usize>)>,
}

/// A multi-array input: a name, element type, shape and row-major bytes.
#[derive(Debug, Clone, Copy)]
pub struct MultiArrayRef<'a> {
    /// Input feature name.
    pub name: &'a str,
    /// Element type.
    pub dtype: ArrayDType,
    /// Shape, outermost dimension first.
    pub shape: &'a [usize],
    /// Row-major (C-order) element bytes, native endian;
    /// `len == product(shape) * dtype.size()`.
    pub data: &'a [u8],
}

/// A multi-array output, copied out of Core ML into row-major bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiArray {
    /// Output feature name.
    pub name: String,
    /// Element type Core ML produced.
    pub dtype: ArrayDType,
    /// Shape, outermost dimension first.
    pub shape: Vec<usize>,
    /// Row-major element bytes, native endian.
    pub data: Vec<u8>,
}

/// Errors from the Core ML wrappers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreMlError {
    /// Not an Apple target, or the OS lacks the required Core ML API.
    Unavailable,
    /// A Core ML call failed. `op` is the selector; `message` is the
    /// `NSError` description.
    CoreMl {
        /// Objective-C selector that failed.
        op: &'static str,
        /// `-[NSError localizedDescription]`.
        message: String,
    },
    /// A caller-supplied value was rejected before reaching Core ML.
    InvalidArgument(String),
}

impl fmt::Display for CoreMlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreMlError::Unavailable => f.write_str("Core ML is not available on this target"),
            CoreMlError::CoreMl { op, message } => write!(f, "{op}: {message}"),
            CoreMlError::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
        }
    }
}

impl std::error::Error for CoreMlError {}

/// Whether Core ML can be used: an Apple target whose OS provides
/// `+[MLModel availableComputeDevices]` (macOS 14 / iOS 17).
pub fn is_available() -> bool {
    #[cfg(target_vendor = "apple")]
    {
        crate::imp::is_available()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        false
    }
}

/// The compute devices Core ML can use, in Core ML's order. Empty when
/// [`is_available`] is `false`.
pub fn compute_devices() -> Vec<ComputeDevice> {
    #[cfg(target_vendor = "apple")]
    {
        crate::imp::compute_devices()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        Vec::new()
    }
}

/// Compile a `.mlmodel` or `.mlpackage` into a `.mlmodelc` with
/// `+[MLModel compileModelAtURL:error:]`. Core ML writes the result to a
/// temporary directory and returns its path; move it to keep it.
pub fn compile_model(source: &Path) -> Result<PathBuf, CoreMlError> {
    #[cfg(target_vendor = "apple")]
    {
        crate::imp::compile_model(source)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = source;
        Err(CoreMlError::Unavailable)
    }
}

/// A loaded Core ML model (`MLModel`).
///
/// Not `Send` / `Sync`: Core ML documents `MLModel` prediction as safe only
/// from one thread at a time, so share it by loading one per thread.
pub struct Model {
    #[cfg(target_vendor = "apple")]
    pub(crate) inner: crate::imp::ModelInner,
    #[cfg(not(target_vendor = "apple"))]
    _never: core::convert::Infallible,
}

impl Model {
    /// Load a compiled `.mlmodelc` directory
    /// (`+[MLModel modelWithContentsOfURL:configuration:error:]`), allowed to
    /// run on `units`.
    pub fn load(path: &Path, units: ComputeUnits) -> Result<Self, CoreMlError> {
        #[cfg(target_vendor = "apple")]
        {
            crate::imp::load(path, units)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (path, units);
            Err(CoreMlError::Unavailable)
        }
    }

    /// The model's inputs (`modelDescription.inputDescriptionsByName`),
    /// sorted by name.
    pub fn inputs(&self) -> Vec<FeatureInfo> {
        #[cfg(target_vendor = "apple")]
        {
            self.inner.features(true)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            match self._never {}
        }
    }

    /// The model's outputs (`modelDescription.outputDescriptionsByName`),
    /// sorted by name.
    pub fn outputs(&self) -> Vec<FeatureInfo> {
        #[cfg(target_vendor = "apple")]
        {
            self.inner.features(false)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            match self._never {}
        }
    }

    /// Run one prediction (`-[MLModel predictionFromFeatures:error:]`).
    ///
    /// Each input is copied into a new `MLMultiArray`. Every multi-array
    /// output is copied back out in row-major order; outputs of other
    /// feature types are skipped. Results are sorted by name.
    pub fn predict(&self, inputs: &[MultiArrayRef<'_>]) -> Result<Vec<MultiArray>, CoreMlError> {
        validate_inputs(inputs)?;
        #[cfg(target_vendor = "apple")]
        {
            self.inner.predict(inputs)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            match self._never {}
        }
    }
}

/// Reject inputs whose byte count does not match `product(shape) * size`.
pub(crate) fn validate_inputs(inputs: &[MultiArrayRef<'_>]) -> Result<(), CoreMlError> {
    for i in inputs {
        let n = i.shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
        let want = n.and_then(|n| n.checked_mul(i.dtype.size()));
        if want != Some(i.data.len()) {
            return Err(CoreMlError::InvalidArgument(format!(
                "input `{}`: {} bytes for shape {:?} of {:?}",
                i.name,
                i.data.len(),
                i.shape,
                i.dtype
            )));
        }
    }
    Ok(())
}

/// Row-major (C-order) strides, in elements, for `shape`.
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
pub(crate) fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// Copy `shape` elements of `elem` bytes between two strided layouts.
/// Strides are in elements. Used where Core ML picks a padded layout.
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
pub(crate) fn strided_copy(
    src: &[u8],
    src_strides: &[usize],
    dst: &mut [u8],
    dst_strides: &[usize],
    shape: &[usize],
    elem: usize,
) {
    if shape.contains(&0) {
        return;
    }
    let mut idx = vec![0usize; shape.len()];
    loop {
        let so: usize = idx.iter().zip(src_strides).map(|(i, s)| i * s).sum();
        let d: usize = idx.iter().zip(dst_strides).map(|(i, s)| i * s).sum();
        dst[d * elem..(d + 1) * elem].copy_from_slice(&src[so * elem..(so + 1) * elem]);
        let mut k = shape.len();
        loop {
            if k == 0 {
                return;
            }
            k -= 1;
            idx[k] += 1;
            if idx[k] < shape[k] {
                break;
            }
            idx[k] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enum_values_match_core_ml_headers() {
        // MLModelConfiguration.h / MLMultiArray.h / MLFeatureType.h.
        assert_eq!(ComputeUnits::CpuOnly.raw(), 0);
        assert_eq!(ComputeUnits::CpuAndGpu.raw(), 1);
        assert_eq!(ComputeUnits::All.raw(), 2);
        assert_eq!(ComputeUnits::CpuAndNeuralEngine.raw(), 3);
        for d in [
            ArrayDType::F16,
            ArrayDType::F32,
            ArrayDType::F64,
            ArrayDType::I32,
            ArrayDType::I8,
        ] {
            assert_eq!(ArrayDType::from_raw(d.raw()), Some(d));
        }
        assert_eq!(ArrayDType::F32.raw(), 65568);
        assert_eq!(FeatureKind::from_raw(5), FeatureKind::MultiArray);
        assert_eq!(FeatureKind::from_raw(0), FeatureKind::Other(0));
    }

    #[test]
    fn strides_and_strided_copy() {
        assert_eq!(contiguous_strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(contiguous_strides(&[]), Vec::<usize>::new());
        // 2x3 i8 matrix stored with a row pitch of 4.
        let src = [1u8, 2, 3, 0, 4, 5, 6, 0];
        let mut dst = [0u8; 6];
        strided_copy(&src, &[4, 1], &mut dst, &[3, 1], &[2, 3], 1);
        assert_eq!(dst, [1, 2, 3, 4, 5, 6]);
    }

    #[cfg(not(target_vendor = "apple"))]
    #[test]
    fn non_apple_targets_report_unavailable() {
        assert!(!is_available());
        assert!(compute_devices().is_empty());
        assert_eq!(
            Model::load(Path::new("x.mlmodelc"), ComputeUnits::All).err(),
            Some(CoreMlError::Unavailable)
        );
    }

    #[test]
    fn predict_rejects_mismatched_byte_counts() {
        fn input(data: &[u8]) -> MultiArrayRef<'_> {
            MultiArrayRef {
                name: "x",
                dtype: ArrayDType::F32,
                shape: &[2, 3],
                data,
            }
        }
        let ok = [0u8; 24];
        assert!(validate_inputs(&[input(&ok)]).is_ok());
        assert!(matches!(
            validate_inputs(&[input(&ok[..20])]),
            Err(CoreMlError::InvalidArgument(_))
        ));
        let huge = MultiArrayRef {
            name: "y",
            dtype: ArrayDType::F64,
            shape: &[usize::MAX, 2],
            data: &[],
        };
        assert!(validate_inputs(&[huge]).is_err());
    }
}
