//! Apple implementation over `objc2-core-ml`. Every Objective-C call here is
//! a generated binding, so the selectors and signatures come from Apple's
//! headers.

use core::cell::RefCell;
use core::ffi::c_void;
use core::ptr::NonNull;
use std::path::{Path, PathBuf};

use block2::StackBlock;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{sel, AnyThread, ClassType};
use objc2_core_ml::{
    MLCPUComputeDevice, MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider,
    MLFeatureType, MLFeatureValue, MLGPUComputeDevice, MLModel, MLModelConfiguration, MLMultiArray,
    MLMultiArrayDataType, MLNeuralEngineComputeDevice,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSInteger, NSNumber, NSString, NSURL};

use crate::model::{
    contiguous_strides, strided_copy, ArrayDType, ComputeDevice, ComputeDeviceKind, ComputeUnits,
    CoreMlError, FeatureInfo, FeatureKind, Model, MultiArray, MultiArrayRef,
};

fn ns_err(op: &'static str, e: &NSError) -> CoreMlError {
    CoreMlError::CoreMl {
        op,
        message: e.localizedDescription().to_string(),
    }
}

fn file_url(path: &Path) -> Result<Retained<NSURL>, CoreMlError> {
    let s = path
        .to_str()
        .ok_or_else(|| CoreMlError::InvalidArgument(format!("path is not UTF-8: {path:?}")))?;
    Ok(NSURL::fileURLWithPath(&NSString::from_str(s)))
}

fn usizes(a: &NSArray<NSNumber>) -> Vec<usize> {
    a.iter().map(|n| n.as_isize().max(0) as usize).collect()
}

/// `+[MLModel availableComputeDevices]` is the macOS 14 / iOS 17 marker.
pub(crate) fn is_available() -> bool {
    MLModel::class()
        .metaclass()
        .responds_to(sel!(availableComputeDevices))
}

pub(crate) fn compute_devices() -> Vec<ComputeDevice> {
    if !is_available() {
        return Vec::new();
    }
    autoreleasepool(|_| {
        let devices = unsafe { MLModel::availableComputeDevices() };
        devices
            .iter()
            .filter_map(|d| {
                let any: &AnyObject = (*d).as_ref();
                if let Some(ane) = any.downcast_ref::<MLNeuralEngineComputeDevice>() {
                    let cores = unsafe { ane.totalCoreCount() };
                    Some(ComputeDevice {
                        kind: ComputeDeviceKind::NeuralEngine,
                        neural_engine_cores: Some(cores.max(0) as u32),
                    })
                } else if any.downcast_ref::<MLGPUComputeDevice>().is_some() {
                    Some(ComputeDevice {
                        kind: ComputeDeviceKind::Gpu,
                        neural_engine_cores: None,
                    })
                } else if any.downcast_ref::<MLCPUComputeDevice>().is_some() {
                    Some(ComputeDevice {
                        kind: ComputeDeviceKind::Cpu,
                        neural_engine_cores: None,
                    })
                } else {
                    None
                }
            })
            .collect()
    })
}

pub(crate) fn compile_model(source: &Path) -> Result<PathBuf, CoreMlError> {
    let url = file_url(source)?;
    autoreleasepool(|_| {
        // The synchronous form is deprecated in favour of a completion
        // handler; this crate's calls are synchronous by design.
        #[allow(deprecated)]
        let out = unsafe { MLModel::compileModelAtURL_error(&url) }
            .map_err(|e| ns_err("compileModelAtURL:error:", &e))?;
        let path = out.path().ok_or_else(|| CoreMlError::CoreMl {
            op: "compileModelAtURL:error:",
            message: "compiled model URL has no path".into(),
        })?;
        Ok(PathBuf::from(path.to_string()))
    })
}

pub(crate) fn load(path: &Path, units: ComputeUnits) -> Result<Model, CoreMlError> {
    let url = file_url(path)?;
    autoreleasepool(|_| {
        let cfg = unsafe { MLModelConfiguration::new() };
        unsafe { cfg.setComputeUnits(MLComputeUnits(units.raw())) };
        let model = unsafe { MLModel::modelWithContentsOfURL_configuration_error(&url, &cfg) }
            .map_err(|e| ns_err("modelWithContentsOfURL:configuration:error:", &e))?;
        Ok(Model {
            inner: ModelInner { model },
        })
    })
}

pub(crate) struct ModelInner {
    model: Retained<MLModel>,
}

impl ModelInner {
    pub(crate) fn features(&self, inputs: bool) -> Vec<FeatureInfo> {
        autoreleasepool(|_| {
            let desc = unsafe { self.model.modelDescription() };
            let dict = if inputs {
                unsafe { desc.inputDescriptionsByName() }
            } else {
                unsafe { desc.outputDescriptionsByName() }
            };
            let mut v: Vec<FeatureInfo> = dict
                .allValues()
                .iter()
                .map(|fd| {
                    let kind = FeatureKind::from_raw(unsafe { fd.r#type() }.0);
                    let array = if kind == FeatureKind::MultiArray {
                        unsafe { fd.multiArrayConstraint() }.map(|c| {
                            let dtype = ArrayDType::from_raw(unsafe { c.dataType() }.0);
                            (dtype, usizes(&*unsafe { c.shape() }))
                        })
                    } else {
                        None
                    };
                    FeatureInfo {
                        name: unsafe { fd.name() }.to_string(),
                        kind,
                        array,
                    }
                })
                .collect();
            v.sort_by(|a, b| a.name.cmp(&b.name));
            v
        })
    }

    pub(crate) fn predict(
        &self,
        inputs: &[MultiArrayRef<'_>],
    ) -> Result<Vec<MultiArray>, CoreMlError> {
        autoreleasepool(|_| {
            let mut keys: Vec<Retained<NSString>> = Vec::with_capacity(inputs.len());
            let mut values: Vec<Retained<MLFeatureValue>> = Vec::with_capacity(inputs.len());
            for i in inputs {
                let arr = new_multi_array(i)?;
                keys.push(NSString::from_str(i.name));
                values.push(unsafe { MLFeatureValue::featureValueWithMultiArray(&arr) });
            }
            let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
            let value_refs: Vec<&MLFeatureValue> = values.iter().map(|v| &**v).collect();
            let dict: Retained<NSDictionary<NSString, MLFeatureValue>> =
                NSDictionary::from_slices(&key_refs, &value_refs);
            // `initWithDictionary:` takes `NSDictionary<NSString, id>`; an
            // `MLFeatureValue` is an `id`, and the generic is erased at runtime.
            let dict: Retained<NSDictionary<NSString, AnyObject>> =
                unsafe { Retained::cast_unchecked(dict) };
            let provider = unsafe {
                MLDictionaryFeatureProvider::initWithDictionary_error(
                    MLDictionaryFeatureProvider::alloc(),
                    &dict,
                )
            }
            .map_err(|e| ns_err("initWithDictionary:error:", &e))?;
            let provider: &ProtocolObject<dyn MLFeatureProvider> =
                ProtocolObject::from_ref(&*provider);
            let out = unsafe { self.model.predictionFromFeatures_error(provider) }
                .map_err(|e| ns_err("predictionFromFeatures:error:", &e))?;

            let mut names: Vec<String> = unsafe { out.featureNames() }
                .iter()
                .map(|n| n.to_string())
                .collect();
            names.sort();
            let mut results = Vec::new();
            for name in names {
                let Some(fv) = (unsafe { out.featureValueForName(&NSString::from_str(&name)) })
                else {
                    continue;
                };
                if unsafe { fv.r#type() } != MLFeatureType::MultiArray {
                    continue;
                }
                let Some(arr) = (unsafe { fv.multiArrayValue() }) else {
                    continue;
                };
                results.push(read_multi_array(name, &arr)?);
            }
            Ok(results)
        })
    }
}

/// Allocate an `MLMultiArray` for `i` and copy its row-major bytes in,
/// honouring whatever strides Core ML chose for the backing buffer.
fn new_multi_array(i: &MultiArrayRef<'_>) -> Result<Retained<MLMultiArray>, CoreMlError> {
    let dims: Vec<Retained<NSNumber>> = i
        .shape
        .iter()
        .map(|&d| NSNumber::new_isize(d as isize))
        .collect();
    let shape = NSArray::from_retained_slice(&dims);
    let arr = unsafe {
        MLMultiArray::initWithShape_dataType_error(
            MLMultiArray::alloc(),
            &shape,
            MLMultiArrayDataType(i.dtype.raw()),
        )
    }
    .map_err(|e| ns_err("initWithShape:dataType:error:", &e))?;

    let contiguous = contiguous_strides(i.shape);
    let elem = i.dtype.size();
    let fill = StackBlock::new(
        |bytes: NonNull<c_void>, size: NSInteger, strides: NonNull<NSArray<NSNumber>>| {
            let strides = usizes(unsafe { strides.as_ref() });
            let dst = unsafe {
                core::slice::from_raw_parts_mut(bytes.as_ptr().cast::<u8>(), size.max(0) as usize)
            };
            if strides == contiguous {
                dst[..i.data.len()].copy_from_slice(i.data);
            } else {
                strided_copy(i.data, &contiguous, dst, &strides, i.shape, elem);
            }
        },
    );
    unsafe { arr.getMutableBytesWithHandler(&fill) };
    Ok(arr)
}

/// Copy an `MLMultiArray` out into row-major bytes.
fn read_multi_array(name: String, arr: &MLMultiArray) -> Result<MultiArray, CoreMlError> {
    let raw = unsafe { arr.dataType() }.0;
    let dtype = ArrayDType::from_raw(raw).ok_or_else(|| CoreMlError::CoreMl {
        op: "dataType",
        message: format!("output `{name}` has unsupported MLMultiArrayDataType {raw:#x}"),
    })?;
    let shape = usizes(&*unsafe { arr.shape() });
    let strides = usizes(&*unsafe { arr.strides() });
    let contiguous = contiguous_strides(&shape);
    let elem = dtype.size();
    let n: usize = shape.iter().product();
    let out = RefCell::new(vec![0u8; n * elem]);
    let read = StackBlock::new(|bytes: NonNull<c_void>, size: NSInteger| {
        let src = unsafe {
            core::slice::from_raw_parts(bytes.as_ptr().cast::<u8>(), size.max(0) as usize)
        };
        let mut out = out.borrow_mut();
        if strides == contiguous {
            let len = out.len();
            out.copy_from_slice(&src[..len]);
        } else {
            strided_copy(src, &strides, &mut out, &contiguous, &shape, elem);
        }
    });
    unsafe { arr.getBytesWithHandler(&read) };
    Ok(MultiArray {
        name,
        dtype,
        shape: shape.clone(),
        data: out.into_inner(),
    })
}
