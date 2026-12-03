//! Safe wrappers over the NNAPI device, model, compilation and execution
//! objects. Each call maps to one NNAPI function; errors carry its name.
//!
//! NNAPI builds a graph from operands and operation codes, compiles it for a
//! set of devices, and executes it. This crate passes that graph through as
//! the caller describes it — like QNN's raw graph API — and adds no
//! operations of its own.

use core::ffi::{c_char, c_void, CStr};
use core::fmt;
use core::marker::PhantomData;
use core::ptr;
use std::ffi::CString;

use crate::sys::{
    self, ANeuralNetworksCompilation, ANeuralNetworksDevice, ANeuralNetworksExecution,
    ANeuralNetworksModel, ANeuralNetworksOperandType, DeviceTypeCode, OperandCode, OperationCode,
    PreferenceCode, PriorityCode, ResultCode,
};

/// Errors from the NNAPI wrappers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NnapiError {
    /// `libneuralnetworks.so` could not be loaded (not Android, or older
    /// than Android 10 / API 29).
    Unavailable(sys::LoadError),
    /// The loaded library lacks a newer entry point.
    MissingSymbol(&'static str),
    /// An NNAPI call returned a non-zero `ResultCode`.
    Call {
        /// NNAPI function that failed.
        op: &'static str,
        /// What it returned.
        code: ResultCode,
    },
    /// A caller-supplied value was rejected before reaching NNAPI.
    InvalidArgument(String),
}

impl fmt::Display for NnapiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NnapiError::Unavailable(e) => write!(f, "NNAPI unavailable: {e}"),
            NnapiError::MissingSymbol(s) => write!(f, "NNAPI: `{s}` not exported by this release"),
            NnapiError::Call { op, code } => write!(f, "{op} failed: {code:?}"),
            NnapiError::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
        }
    }
}

impl std::error::Error for NnapiError {}

/// Result alias for this crate.
pub type Result<T> = core::result::Result<T, NnapiError>;

fn fns() -> Result<&'static sys::Fns> {
    sys::fns().map_err(|e| NnapiError::Unavailable(e.clone()))
}

#[inline]
fn check(op: &'static str, r: i32) -> Result<()> {
    if r == 0 {
        Ok(())
    } else {
        Err(NnapiError::Call {
            op,
            code: ResultCode(r),
        })
    }
}

/// Whether `libneuralnetworks.so` (API 29+) loaded.
pub fn is_available() -> bool {
    sys::fns().is_ok()
}

/// `ANeuralNetworks_getRuntimeFeatureLevel` (API 31+). `None` when NNAPI is
/// unavailable or older than API 31.
pub fn runtime_feature_level() -> Option<i64> {
    let f = sys::fns().ok()?.ANeuralNetworks_getRuntimeFeatureLevel?;
    Some(unsafe { f() })
}

/// Short form of a feature level: `fl1`–`fl5` for levels 27–31, `fl6`+ for
/// `1000006`+, otherwise the raw number.
pub fn feature_level_name(level: i64) -> String {
    match level {
        27..=31 => format!("fl{}", level - 26),
        1_000_006..=1_000_099 => format!("fl{}", level - 1_000_000),
        other => other.to_string(),
    }
}

/// One NNAPI device (`ANeuralNetworksDevice`). The handle is owned by the
/// runtime and valid for the life of the process.
#[derive(Clone)]
pub struct Device {
    raw: *const ANeuralNetworksDevice,
    /// Index passed to `ANeuralNetworks_getDevice`.
    pub index: u32,
    /// `ANeuralNetworksDevice_getName`, e.g. `nnapi-reference`, `google-edgetpu`.
    pub name: String,
    /// `ANeuralNetworksDevice_getVersion` — the driver's version string.
    pub version: String,
    /// `ANeuralNetworksDevice_getType`.
    pub kind: DeviceTypeCode,
    /// `ANeuralNetworksDevice_getFeatureLevel`.
    pub feature_level: i64,
}

// The runtime owns device handles for the process lifetime and documents
// them as usable from any thread.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("index", &self.index)
            .field("name", &self.name)
            .field("version", &self.version)
            .field("kind", &self.kind)
            .field("feature_level", &self.feature_level)
            .finish()
    }
}

impl Device {
    /// The raw `ANeuralNetworksDevice*`.
    pub fn raw(&self) -> *const ANeuralNetworksDevice {
        self.raw
    }

    /// `ANeuralNetworksDevice_wait` (API 30): block until the device is
    /// ready after a driver restart.
    pub fn wait(&self) -> Result<()> {
        let f = fns()?
            .ANeuralNetworksDevice_wait
            .ok_or(NnapiError::MissingSymbol("ANeuralNetworksDevice_wait"))?;
        check("ANeuralNetworksDevice_wait", unsafe { f(self.raw) })
    }
}

unsafe fn c_str(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// Every device NNAPI exposes, in index order. Always includes the
/// runtime's own CPU implementation (`nnapi-reference`).
pub fn devices() -> Result<Vec<Device>> {
    let f = fns()?;
    let mut n = 0u32;
    check("ANeuralNetworks_getDeviceCount", unsafe {
        (f.ANeuralNetworks_getDeviceCount)(&mut n)
    })?;
    let mut out = Vec::with_capacity(n as usize);
    for index in 0..n {
        let mut raw: *mut ANeuralNetworksDevice = ptr::null_mut();
        check("ANeuralNetworks_getDevice", unsafe {
            (f.ANeuralNetworks_getDevice)(index, &mut raw)
        })?;
        let (mut name, mut version) = (ptr::null(), ptr::null());
        let (mut kind, mut level) = (0i32, 0i64);
        unsafe {
            check(
                "ANeuralNetworksDevice_getName",
                (f.ANeuralNetworksDevice_getName)(raw, &mut name),
            )?;
            check(
                "ANeuralNetworksDevice_getVersion",
                (f.ANeuralNetworksDevice_getVersion)(raw, &mut version),
            )?;
            check(
                "ANeuralNetworksDevice_getType",
                (f.ANeuralNetworksDevice_getType)(raw, &mut kind),
            )?;
            check(
                "ANeuralNetworksDevice_getFeatureLevel",
                (f.ANeuralNetworksDevice_getFeatureLevel)(raw, &mut level),
            )?;
        }
        out.push(Device {
            raw,
            index,
            name: unsafe { c_str(name) },
            version: unsafe { c_str(version) },
            kind: DeviceTypeCode(kind),
            feature_level: level,
        });
    }
    Ok(out)
}

/// An operand's type: `ANeuralNetworksOperandType` with owned dimensions.
#[derive(Debug, Clone, PartialEq)]
pub struct OperandType {
    /// Operand code.
    pub code: OperandCode,
    /// Dimensions; empty for scalars. A `0` marks an unknown dimension.
    pub dims: Vec<u32>,
    /// Quantization scale; `0.0` when not applicable.
    pub scale: f32,
    /// Quantization zero point; `0` when not applicable.
    pub zero_point: i32,
}

impl OperandType {
    /// A scalar operand (`dims` empty).
    pub fn scalar(code: OperandCode) -> Self {
        Self {
            code,
            dims: Vec::new(),
            scale: 0.0,
            zero_point: 0,
        }
    }

    /// A tensor operand.
    pub fn tensor(code: OperandCode, dims: &[u32]) -> Self {
        Self {
            code,
            dims: dims.to_vec(),
            scale: 0.0,
            zero_point: 0,
        }
    }

    /// The C struct; borrows `self.dims`.
    pub fn as_raw(&self) -> ANeuralNetworksOperandType {
        ANeuralNetworksOperandType {
            type_: self.code.raw(),
            dimensionCount: self.dims.len() as u32,
            dimensions: if self.dims.is_empty() {
                ptr::null()
            } else {
                self.dims.as_ptr()
            },
            scale: self.scale,
            zeroPoint: self.zero_point,
        }
    }
}

/// An NNAPI model under construction or finished (`ANeuralNetworksModel`).
pub struct Model {
    f: &'static sys::Fns,
    raw: *mut ANeuralNetworksModel,
    operands: u32,
    /// Operand values larger than `MAX_SIZE_OF_IMMEDIATELY_COPIED_VALUES`
    /// are referenced, not copied, by NNAPI; the model keeps them alive.
    values: Vec<Box<[u8]>>,
    finished: bool,
}

impl Model {
    /// `ANeuralNetworksModel_create`.
    pub fn new() -> Result<Self> {
        let f = fns()?;
        let mut raw = ptr::null_mut();
        check("ANeuralNetworksModel_create", unsafe {
            (f.ANeuralNetworksModel_create)(&mut raw)
        })?;
        Ok(Self {
            f,
            raw,
            operands: 0,
            values: Vec::new(),
            finished: false,
        })
    }

    /// `ANeuralNetworksModel_addOperand`; returns the new operand's index.
    pub fn add_operand(&mut self, ty: &OperandType) -> Result<u32> {
        let raw = ty.as_raw();
        check("ANeuralNetworksModel_addOperand", unsafe {
            (self.f.ANeuralNetworksModel_addOperand)(self.raw, &raw)
        })?;
        let i = self.operands;
        self.operands += 1;
        Ok(i)
    }

    /// `ANeuralNetworksModel_setOperandValue`: make operand `index` a
    /// constant. The bytes are kept alive with the model.
    pub fn set_operand_value(&mut self, index: u32, value: &[u8]) -> Result<()> {
        let owned: Box<[u8]> = value.into();
        check("ANeuralNetworksModel_setOperandValue", unsafe {
            (self.f.ANeuralNetworksModel_setOperandValue)(
                self.raw,
                index as i32,
                owned.as_ptr().cast(),
                owned.len(),
            )
        })?;
        if owned.len() > sys::MAX_SIZE_OF_IMMEDIATELY_COPIED_VALUES {
            self.values.push(owned);
        }
        Ok(())
    }

    /// `ANeuralNetworksModel_addOperation`.
    pub fn add_operation(
        &mut self,
        op: OperationCode,
        inputs: &[u32],
        outputs: &[u32],
    ) -> Result<()> {
        check("ANeuralNetworksModel_addOperation", unsafe {
            (self.f.ANeuralNetworksModel_addOperation)(
                self.raw,
                op.raw(),
                inputs.len() as u32,
                inputs.as_ptr(),
                outputs.len() as u32,
                outputs.as_ptr(),
            )
        })
    }

    /// `ANeuralNetworksModel_identifyInputsAndOutputs`.
    pub fn identify_inputs_and_outputs(&mut self, inputs: &[u32], outputs: &[u32]) -> Result<()> {
        check("ANeuralNetworksModel_identifyInputsAndOutputs", unsafe {
            (self.f.ANeuralNetworksModel_identifyInputsAndOutputs)(
                self.raw,
                inputs.len() as u32,
                inputs.as_ptr(),
                outputs.len() as u32,
                outputs.as_ptr(),
            )
        })
    }

    /// `ANeuralNetworksModel_relaxComputationFloat32toFloat16` (API 28):
    /// allow fp32 operations to run in fp16.
    pub fn relax_f32_to_f16(&mut self, allow: bool) -> Result<()> {
        let f = self
            .f
            .ANeuralNetworksModel_relaxComputationFloat32toFloat16
            .ok_or(NnapiError::MissingSymbol(
                "ANeuralNetworksModel_relaxComputationFloat32toFloat16",
            ))?;
        check(
            "ANeuralNetworksModel_relaxComputationFloat32toFloat16",
            unsafe { f(self.raw, allow) },
        )
    }

    /// `ANeuralNetworksModel_finish`. Required before compiling.
    pub fn finish(&mut self) -> Result<()> {
        check("ANeuralNetworksModel_finish", unsafe {
            (self.f.ANeuralNetworksModel_finish)(self.raw)
        })?;
        self.finished = true;
        Ok(())
    }

    /// `ANeuralNetworksModel_getSupportedOperationsForDevices`: for each
    /// operation, in the order added, whether any of `devices` can run it.
    /// The model must be finished.
    pub fn supported_operations(
        &self,
        devices: &[Device],
        operation_count: usize,
    ) -> Result<Vec<bool>> {
        if !self.finished {
            return Err(NnapiError::InvalidArgument("model is not finished".into()));
        }
        let raws: Vec<*const ANeuralNetworksDevice> = devices.iter().map(|d| d.raw).collect();
        let mut out = vec![false; operation_count];
        check(
            "ANeuralNetworksModel_getSupportedOperationsForDevices",
            unsafe {
                (self.f.ANeuralNetworksModel_getSupportedOperationsForDevices)(
                    self.raw,
                    raws.as_ptr(),
                    raws.len() as u32,
                    out.as_mut_ptr(),
                )
            },
        )?;
        Ok(out)
    }

    /// Number of operands added so far.
    pub fn operand_count(&self) -> u32 {
        self.operands
    }

    /// The raw `ANeuralNetworksModel*`.
    pub fn raw(&self) -> *mut ANeuralNetworksModel {
        self.raw
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { (self.f.ANeuralNetworksModel_free)(self.raw) };
    }
}

/// A compilation of a finished [`Model`] (`ANeuralNetworksCompilation`).
/// Borrows the model, which NNAPI requires to outlive it.
pub struct Compilation<'m> {
    f: &'static sys::Fns,
    raw: *mut ANeuralNetworksCompilation,
    _model: PhantomData<&'m Model>,
}

impl<'m> Compilation<'m> {
    /// `ANeuralNetworksCompilation_create`: let NNAPI choose the devices.
    pub fn new(model: &'m Model) -> Result<Self> {
        let mut raw = ptr::null_mut();
        check("ANeuralNetworksCompilation_create", unsafe {
            (model.f.ANeuralNetworksCompilation_create)(model.raw, &mut raw)
        })?;
        Ok(Self {
            f: model.f,
            raw,
            _model: PhantomData,
        })
    }

    /// `ANeuralNetworksCompilation_createForDevices`: compile for exactly
    /// `devices`. Fails if they cannot run every operation between them.
    pub fn for_devices(model: &'m Model, devices: &[Device]) -> Result<Self> {
        if devices.is_empty() {
            return Err(NnapiError::InvalidArgument("no devices given".into()));
        }
        let raws: Vec<*const ANeuralNetworksDevice> = devices.iter().map(|d| d.raw).collect();
        let mut raw = ptr::null_mut();
        check("ANeuralNetworksCompilation_createForDevices", unsafe {
            (model.f.ANeuralNetworksCompilation_createForDevices)(
                model.raw,
                raws.as_ptr(),
                raws.len() as u32,
                &mut raw,
            )
        })?;
        Ok(Self {
            f: model.f,
            raw,
            _model: PhantomData,
        })
    }

    /// `ANeuralNetworksCompilation_setPreference`.
    pub fn set_preference(&mut self, p: PreferenceCode) -> Result<()> {
        check("ANeuralNetworksCompilation_setPreference", unsafe {
            (self.f.ANeuralNetworksCompilation_setPreference)(self.raw, p.raw())
        })
    }

    /// `ANeuralNetworksCompilation_setPriority` (API 30).
    pub fn set_priority(&mut self, p: PriorityCode) -> Result<()> {
        let f = self
            .f
            .ANeuralNetworksCompilation_setPriority
            .ok_or(NnapiError::MissingSymbol(
                "ANeuralNetworksCompilation_setPriority",
            ))?;
        check("ANeuralNetworksCompilation_setPriority", unsafe {
            f(self.raw, p.raw())
        })
    }

    /// `ANeuralNetworksCompilation_setTimeout` (API 30), in nanoseconds.
    /// Only valid on a compilation made with [`for_devices`](Self::for_devices)
    /// for a single device.
    pub fn set_timeout(&mut self, nanos: u64) -> Result<()> {
        let f = self
            .f
            .ANeuralNetworksCompilation_setTimeout
            .ok_or(NnapiError::MissingSymbol(
                "ANeuralNetworksCompilation_setTimeout",
            ))?;
        check("ANeuralNetworksCompilation_setTimeout", unsafe {
            f(self.raw, nanos)
        })
    }

    /// `ANeuralNetworksCompilation_setCaching`: let drivers cache compiled
    /// artifacts under `dir`, keyed by `token`.
    pub fn set_caching(
        &mut self,
        dir: &str,
        token: &[u8; sys::BYTE_SIZE_OF_CACHE_TOKEN],
    ) -> Result<()> {
        let dir = CString::new(dir)
            .map_err(|_| NnapiError::InvalidArgument("cache dir has a NUL".into()))?;
        check("ANeuralNetworksCompilation_setCaching", unsafe {
            (self.f.ANeuralNetworksCompilation_setCaching)(self.raw, dir.as_ptr(), token.as_ptr())
        })
    }

    /// `ANeuralNetworksCompilation_finish`. Required before executing.
    pub fn finish(&mut self) -> Result<()> {
        check("ANeuralNetworksCompilation_finish", unsafe {
            (self.f.ANeuralNetworksCompilation_finish)(self.raw)
        })
    }

    /// The raw `ANeuralNetworksCompilation*`.
    pub fn raw(&self) -> *mut ANeuralNetworksCompilation {
        self.raw
    }
}

impl Drop for Compilation<'_> {
    fn drop(&mut self) {
        unsafe { (self.f.ANeuralNetworksCompilation_free)(self.raw) };
    }
}

/// One execution of a finished [`Compilation`] (`ANeuralNetworksExecution`).
///
/// Input and output buffers are borrowed for `'b` and must stay valid until
/// [`compute`](Self::compute) returns, which the borrow enforces.
pub struct Execution<'c, 'b> {
    f: &'static sys::Fns,
    raw: *mut ANeuralNetworksExecution,
    _compilation: PhantomData<&'c ()>,
    _buffers: PhantomData<&'b mut [u8]>,
}

impl<'c, 'b> Execution<'c, 'b> {
    /// `ANeuralNetworksExecution_create`.
    pub fn new(compilation: &'c Compilation<'_>) -> Result<Self> {
        let mut raw = ptr::null_mut();
        check("ANeuralNetworksExecution_create", unsafe {
            (compilation.f.ANeuralNetworksExecution_create)(compilation.raw, &mut raw)
        })?;
        Ok(Self {
            f: compilation.f,
            raw,
            _compilation: PhantomData,
            _buffers: PhantomData,
        })
    }

    /// `ANeuralNetworksExecution_setInput` for model input `index`. `ty`
    /// overrides the operand type (for unspecified dimensions); `None` uses
    /// the model's.
    pub fn set_input(
        &mut self,
        index: u32,
        ty: Option<&OperandType>,
        data: &'b [u8],
    ) -> Result<()> {
        let raw_ty = ty.map(OperandType::as_raw);
        check("ANeuralNetworksExecution_setInput", unsafe {
            (self.f.ANeuralNetworksExecution_setInput)(
                self.raw,
                index as i32,
                raw_ty.as_ref().map_or(ptr::null(), |t| t as *const _),
                data.as_ptr().cast::<c_void>(),
                data.len(),
            )
        })
    }

    /// `ANeuralNetworksExecution_setOutput` for model output `index`.
    pub fn set_output(
        &mut self,
        index: u32,
        ty: Option<&OperandType>,
        data: &'b mut [u8],
    ) -> Result<()> {
        let raw_ty = ty.map(OperandType::as_raw);
        check("ANeuralNetworksExecution_setOutput", unsafe {
            (self.f.ANeuralNetworksExecution_setOutput)(
                self.raw,
                index as i32,
                raw_ty.as_ref().map_or(ptr::null(), |t| t as *const _),
                data.as_mut_ptr().cast::<c_void>(),
                data.len(),
            )
        })
    }

    /// `ANeuralNetworksExecution_compute`: run synchronously. Consumes the
    /// execution; output buffers hold the results when it returns `Ok`.
    pub fn compute(self) -> Result<()> {
        check("ANeuralNetworksExecution_compute", unsafe {
            (self.f.ANeuralNetworksExecution_compute)(self.raw)
        })
    }

    /// The raw `ANeuralNetworksExecution*`.
    pub fn raw(&self) -> *mut ANeuralNetworksExecution {
        self.raw
    }
}

impl Drop for Execution<'_, '_> {
    fn drop(&mut self) {
        unsafe { (self.f.ANeuralNetworksExecution_free)(self.raw) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_level_names() {
        assert_eq!(feature_level_name(27), "fl1");
        assert_eq!(feature_level_name(31), "fl5");
        assert_eq!(feature_level_name(1_000_008), "fl8");
        assert_eq!(feature_level_name(42), "42");
    }

    #[test]
    fn operand_type_raw_borrows_dims() {
        let t = OperandType::tensor(OperandCode::TensorFloat32, &[2, 3]);
        let r = t.as_raw();
        assert_eq!(r.type_, 3);
        assert_eq!(r.dimensionCount, 2);
        assert_eq!(unsafe { *r.dimensions.add(1) }, 3);
        let s = OperandType::scalar(OperandCode::Int32).as_raw();
        assert!(s.dimensions.is_null());
        assert_eq!(s.dimensionCount, 0);
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn unavailable_off_android() {
        assert!(!is_available());
        assert!(matches!(devices(), Err(NnapiError::Unavailable(_))));
        assert!(matches!(Model::new(), Err(NnapiError::Unavailable(_))));
    }
}
