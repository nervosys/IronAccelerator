//! Safe MIOpen handle and descriptor plumbing — AMD's cuDNN analogue.
//!
//! Wraps `miopenHandle_t`, `miopenTensorDescriptor_t`,
//! `miopenConvolutionDescriptor_t`, and `miopenActivationDescriptor_t` with
//! RAII destruction and a process-wide race-free handle cache per device
//! ordinal. Higher-level convolution / fused-op recipes compose these handles.

use crate::drv::{self, Stream};
use iron_rocm_sys::miopen as sys;
use ironaccelerator_core::{BackendKind, Error, Result};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

pub use sys::{
    MiopenActivationMode as ActivationMode, MiopenConvolutionMode as ConvolutionMode,
    MiopenDataType as DataType,
};

fn fns() -> Result<&'static sys::MiopenFns> {
    sys::fns().map_err(|e| {
        Error::Other(Box::leak(
            format!("miopen not available: {e}").into_boxed_str(),
        ))
    })
}

fn check(_op: &'static str, s: sys::MiopenStatus) -> Result<()> {
    if s.is_ok() {
        Ok(())
    } else {
        Err(Error::Backend {
            backend: BackendKind::Rocm,
            code: s.raw() as i64,
        })
    }
}

/// Returns `true` if `libMIOpen` loads successfully.
pub fn is_available() -> bool {
    sys::is_available()
}

/// Queries the MIOpen runtime version `(major, minor, patch)` via `miopenGetVersion`.
pub fn version() -> Result<(usize, usize, usize)> {
    let f = fns()?;
    let (mut maj, mut min, mut patch) = (0usize, 0usize, 0usize);
    unsafe {
        check(
            "miopenGetVersion",
            (f.miopenGetVersion)(&mut maj, &mut min, &mut patch),
        )?;
    }
    Ok((maj, min, patch))
}

/// Owned MIOpen handle (`miopenCreate`), bound to a HIP device.
pub struct Miopen {
    handle: sys::MiopenHandle,
    _device: Arc<drv::Device>,
}

unsafe impl Send for Miopen {}
unsafe impl Sync for Miopen {}

impl Miopen {
    /// Creates a new MIOpen handle on `device` via `miopenCreate`.
    pub fn new(device: Arc<drv::Device>) -> Result<Arc<Self>> {
        device.bind()?;
        let f = fns()?;
        let mut h = sys::MiopenHandle::default();
        unsafe {
            check("miopenCreate", (f.miopenCreate)(&mut h))?;
        }
        Ok(Arc::new(Self {
            handle: h,
            _device: device,
        }))
    }

    /// Rebinds this handle to `stream` via `miopenSetStream`.
    pub fn set_stream(&self, stream: &Stream) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "miopenSetStream",
                (f.miopenSetStream)(self.handle, stream.raw()),
            )
        }
    }

    /// Returns the raw `miopenHandle_t`.
    #[inline]
    pub fn raw(&self) -> sys::MiopenHandle {
        self.handle
    }
}

impl Drop for Miopen {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.miopenDestroy)(self.handle);
            }
        }
    }
}

static HANDLES: once_cell::sync::Lazy<Mutex<HashMap<u32, Arc<Miopen>>>> =
    once_cell::sync::Lazy::new(|| Mutex::new(HashMap::new()));

/// Returns the process-wide MIOpen handle for `stream`'s device, binding it to
/// `stream` before returning. Uses double-checked insertion so concurrent
/// misses converge on one shared `Arc<Miopen>`.
pub fn handle_for(stream: &Arc<Stream>) -> Result<Arc<Miopen>> {
    let device = stream.device();
    let ord = device.ordinal();
    let existing = {
        let g = HANDLES.lock();
        g.get(&ord).cloned()
    };
    let handle = match existing {
        Some(h) => h,
        None => {
            let created = Miopen::new(device.clone())?;
            let mut g = HANDLES.lock();
            g.entry(ord).or_insert(created).clone()
        }
    };
    handle.set_stream(stream)?;
    Ok(handle)
}

/// Owned `miopenTensorDescriptor_t`.
pub struct TensorDesc {
    raw: sys::MiopenTensorDescriptor,
}

unsafe impl Send for TensorDesc {}
unsafe impl Sync for TensorDesc {}

impl TensorDesc {
    /// Creates an empty tensor descriptor via `miopenCreateTensorDescriptor`.
    pub fn new() -> Result<Self> {
        let f = fns()?;
        let mut raw = sys::MiopenTensorDescriptor::default();
        unsafe {
            check(
                "miopenCreateTensorDescriptor",
                (f.miopenCreateTensorDescriptor)(&mut raw),
            )?;
        }
        Ok(Self { raw })
    }

    /// Configures a packed NCHW 4-D tensor descriptor via `miopenSet4dTensorDescriptor`.
    pub fn set_4d(&mut self, dtype: DataType, n: i32, c: i32, h: i32, w: i32) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "miopenSet4dTensorDescriptor",
                (f.miopenSet4dTensorDescriptor)(self.raw, dtype, n, c, h, w),
            )
        }
    }

    /// Returns the raw `miopenTensorDescriptor_t`.
    #[inline]
    pub fn raw(&self) -> sys::MiopenTensorDescriptor {
        self.raw
    }
}

impl Drop for TensorDesc {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.miopenDestroyTensorDescriptor)(self.raw);
            }
        }
    }
}

/// Owned `miopenConvolutionDescriptor_t`.
pub struct ConvolutionDesc {
    raw: sys::MiopenConvolutionDescriptor,
}

unsafe impl Send for ConvolutionDesc {}
unsafe impl Sync for ConvolutionDesc {}

impl ConvolutionDesc {
    /// Creates an uninitialised convolution descriptor via `miopenCreateConvolutionDescriptor`.
    pub fn new() -> Result<Self> {
        let f = fns()?;
        let mut raw = sys::MiopenConvolutionDescriptor::default();
        unsafe {
            check(
                "miopenCreateConvolutionDescriptor",
                (f.miopenCreateConvolutionDescriptor)(&mut raw),
            )?;
        }
        Ok(Self { raw })
    }

    /// Initialises a 2-D convolution descriptor via `miopenInitConvolutionDescriptor`.
    pub fn init_2d(
        &mut self,
        mode: ConvolutionMode,
        pad_h: i32,
        pad_w: i32,
        stride_h: i32,
        stride_w: i32,
        dilation_h: i32,
        dilation_w: i32,
    ) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "miopenInitConvolutionDescriptor",
                (f.miopenInitConvolutionDescriptor)(
                    self.raw, mode, pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w,
                ),
            )
        }
    }

    /// Returns the raw `miopenConvolutionDescriptor_t`.
    #[inline]
    pub fn raw(&self) -> sys::MiopenConvolutionDescriptor {
        self.raw
    }
}

impl Drop for ConvolutionDesc {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.miopenDestroyConvolutionDescriptor)(self.raw);
            }
        }
    }
}

/// Owned `miopenActivationDescriptor_t`.
pub struct ActivationDesc {
    raw: sys::MiopenActivationDescriptor,
}

unsafe impl Send for ActivationDesc {}
unsafe impl Sync for ActivationDesc {}

impl ActivationDesc {
    /// Creates an activation descriptor via `miopenCreateActivationDescriptor`.
    pub fn new() -> Result<Self> {
        let f = fns()?;
        let mut raw = sys::MiopenActivationDescriptor::default();
        unsafe {
            check(
                "miopenCreateActivationDescriptor",
                (f.miopenCreateActivationDescriptor)(&mut raw),
            )?;
        }
        Ok(Self { raw })
    }

    /// Configures mode and `(alpha, beta, gamma)` parameters via `miopenSetActivationDescriptor`.
    pub fn set(&mut self, mode: ActivationMode, alpha: f64, beta: f64, gamma: f64) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "miopenSetActivationDescriptor",
                (f.miopenSetActivationDescriptor)(self.raw, mode, alpha, beta, gamma),
            )
        }
    }

    /// Returns the raw `miopenActivationDescriptor_t`.
    #[inline]
    pub fn raw(&self) -> sys::MiopenActivationDescriptor {
        self.raw
    }
}

impl Drop for ActivationDesc {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.miopenDestroyActivationDescriptor)(self.raw);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn availability_probe_does_not_panic() {
        let _ = is_available();
    }
}
