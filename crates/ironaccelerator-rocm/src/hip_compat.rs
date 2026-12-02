//! `cudarc_compat`-shaped drop-in compatibility surface for ROCm/HIP.
//!
//! Mirrors `ironaccelerator_cuda::cudarc_compat` so downstream code written
//! against `CudaDevice` / `CudaSlice` / `CudaStream` / `LaunchAsync` can target
//! AMD GPUs with a mechanical `Cuda*` → `Hip*` swap:
//!
//! ```no_run
//! use ironaccelerator_rocm::hip_compat::*;
//! let dev    = HipDevice::new(0).unwrap();
//! let stream = dev.default_stream();
//! let xs: HipSlice<f32> = stream.htod_copy(vec![1.0f32, 2.0, 3.0]).unwrap();
//! let out: Vec<f32> = stream.dtoh_sync_copy(&xs).unwrap();
//! assert_eq!(out, [1.0, 2.0, 3.0]);
//! ```

use std::sync::Arc;

pub use crate::drv::{
    DeviceBuf as HipSlice, DeviceView as HipView, DeviceViewMut as HipViewMut,
    Error as DriverError, Event as HipEvent, Function as HipFunction, LaunchArgs, LaunchCfg,
    Module as HipModule, Priority, Repr as DeviceRepr, Result as DriverResult, Stream as HipStream,
    ZeroBits,
};
pub use crate::kernel::CompileOptions;

/// Wrapper around [`crate::drv::Device`] paired with a default non-blocking
/// [`HipStream`], mirroring `ironaccelerator_cuda::cudarc_compat::CudaDevice`.
#[derive(Clone)]
pub struct HipDevice {
    device: Arc<crate::drv::Device>,
    default_stream: Arc<HipStream>,
}

impl HipDevice {
    /// Open HIP device `ordinal` and create a default stream.
    pub fn new(ordinal: usize) -> DriverResult<Arc<Self>> {
        let device = crate::drv::Device::open(ordinal as u32)?;
        device.bind()?;
        let default_stream = HipStream::new(device.clone())?;
        Ok(Arc::new(Self {
            device,
            default_stream,
        }))
    }

    /// Number of visible HIP devices.
    pub fn count() -> DriverResult<u32> {
        crate::drv::Device::count()
    }

    /// Alias for [`Self::count`] matching `CudaDevice::device_count`.
    #[inline]
    pub fn device_count() -> DriverResult<u32> {
        Self::count()
    }

    /// Ordinal of this device.
    #[inline]
    pub fn ordinal(&self) -> u32 {
        self.device.ordinal()
    }

    /// Device name via `hipDeviceGetName`.
    #[inline]
    pub fn name(&self) -> DriverResult<String> {
        self.device.name()
    }

    /// Total device memory in bytes.
    #[inline]
    pub fn total_mem(&self) -> DriverResult<usize> {
        self.device.total_mem()
    }

    /// Compute capability `(major, minor)` of this device.
    #[inline]
    pub fn compute_capability(&self) -> DriverResult<(u32, u32)> {
        self.device.compute_capability()
    }

    /// `(free_bytes, total_bytes)` of device memory via `hipMemGetInfo`.
    #[inline]
    pub fn mem_get_info(&self) -> DriverResult<(usize, usize)> {
        self.device.mem_get_info()
    }

    /// Clone the default stream handle.
    #[inline]
    pub fn default_stream(&self) -> Arc<HipStream> {
        self.default_stream.clone()
    }

    /// Create a fresh non-blocking stream on this device.
    pub fn new_stream(&self) -> DriverResult<Arc<HipStream>> {
        HipStream::new(self.device.clone())
    }

    /// Create a non-blocking stream on this device with `priority`.
    pub fn new_stream_with_priority(&self, priority: Priority) -> DriverResult<Arc<HipStream>> {
        HipStream::with_priority(self.device.clone(), priority)
    }

    /// Borrow the underlying [`crate::drv::Device`].
    #[inline]
    pub fn raw(&self) -> &Arc<crate::drv::Device> {
        &self.device
    }

    /// Block until all work on the default stream completes.
    pub fn synchronize(&self) -> DriverResult<()> {
        self.default_stream.synchronize()
    }
}

/// Compile HIP C++ source to a code object using HIPRTC with default options.
pub fn compile_hip(src: &str) -> DriverResult<Vec<u8>> {
    crate::kernel::compile(src, &CompileOptions::default())
}

/// Compile HIP C++ source to a code object using explicit [`CompileOptions`].
pub fn compile_hip_with_opts(src: &str, opts: CompileOptions) -> DriverResult<Vec<u8>> {
    crate::kernel::compile(src, &opts)
}

/// Wrapper around an already-compiled HIP code object (HSACO binary),
/// mirroring `cudarc_compat::Ptx`.
#[derive(Clone, Debug)]
pub struct CodeObject {
    /// Raw HSACO bytes suitable for [`HipModule::load`].
    pub bytes: Vec<u8>,
}

impl CodeObject {
    /// Wrap raw code-object bytes without invoking HIPRTC.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    /// Load a pre-compiled code object from disk.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> std::io::Result<Self> {
        Ok(Self {
            bytes: std::fs::read(path)?,
        })
    }

    /// Borrow the raw code-object bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Marker trait for types exposing a raw `HipDeviceptr`.
pub trait DevicePtr {
    /// Raw device pointer to the start of the buffer or view.
    fn device_ptr(&self) -> iron_rocm_sys::hip::HipDeviceptr;
}

impl<T: DeviceRepr> DevicePtr for HipSlice<T> {
    #[inline]
    fn device_ptr(&self) -> iron_rocm_sys::hip::HipDeviceptr {
        self.device_ptr()
    }
}

impl<'a, T: DeviceRepr> DevicePtr for HipView<'a, T> {
    #[inline]
    fn device_ptr(&self) -> iron_rocm_sys::hip::HipDeviceptr {
        self.device_ptr()
    }
}

impl<'a, T: DeviceRepr> DevicePtr for HipViewMut<'a, T> {
    #[inline]
    fn device_ptr(&self) -> iron_rocm_sys::hip::HipDeviceptr {
        self.device_ptr()
    }
}

/// cudarc-shaped convenience methods on `Arc<HipStream>`.
pub trait HipStreamExt {
    /// Copy a host `Vec` onto the device on this stream.
    fn htod_copy<T: DeviceRepr>(&self, src: Vec<T>) -> DriverResult<HipSlice<T>>;

    /// Copy a host slice onto the device and synchronise the stream.
    fn htod_sync_copy<T: DeviceRepr>(&self, src: &[T]) -> DriverResult<HipSlice<T>>;

    /// Allocate an uninitialised device buffer.
    fn alloc<T: DeviceRepr>(&self, len: usize) -> DriverResult<HipSlice<T>>;

    /// Allocate a zero-initialised device buffer.
    fn alloc_zeros<T: DeviceRepr + ZeroBits>(&self, len: usize) -> DriverResult<HipSlice<T>>;

    /// Copy `src` to a freshly allocated host `Vec` and synchronise the stream.
    fn dtoh_sync_copy<T: DeviceRepr>(&self, src: &HipSlice<T>) -> DriverResult<Vec<T>>;

    /// Copy `src` into a pre-allocated host slice and synchronise the stream.
    fn dtoh_sync_copy_into<T: DeviceRepr>(
        &self,
        src: &HipSlice<T>,
        dst: &mut [T],
    ) -> DriverResult<()>;

    /// Create a fresh event and record it on this stream.
    fn record_event(&self) -> DriverResult<HipEvent>;

    /// Make this stream wait for `event`.
    fn wait(&self, event: &HipEvent) -> DriverResult<()>;

    /// Make this stream wait for any pending work on `other`.
    fn join(&self, other: &Arc<HipStream>) -> DriverResult<()>;
}

impl HipStreamExt for Arc<HipStream> {
    #[inline]
    fn htod_copy<T: DeviceRepr>(&self, src: Vec<T>) -> DriverResult<HipSlice<T>> {
        HipSlice::from_host(self.clone(), &src)
    }

    #[inline]
    fn htod_sync_copy<T: DeviceRepr>(&self, src: &[T]) -> DriverResult<HipSlice<T>> {
        let mut buf = HipSlice::alloc(self.clone(), src.len())?;
        buf.copy_from_host_sync(src)?;
        Ok(buf)
    }

    #[inline]
    fn alloc<T: DeviceRepr>(&self, len: usize) -> DriverResult<HipSlice<T>> {
        HipSlice::alloc(self.clone(), len)
    }

    #[inline]
    fn alloc_zeros<T: DeviceRepr + ZeroBits>(&self, len: usize) -> DriverResult<HipSlice<T>> {
        HipSlice::alloc_zeros(self.clone(), len)
    }

    #[inline]
    fn dtoh_sync_copy<T: DeviceRepr>(&self, src: &HipSlice<T>) -> DriverResult<Vec<T>> {
        let len = src.len();
        let mut out: Vec<std::mem::MaybeUninit<T>> = Vec::with_capacity(len);
        unsafe {
            out.set_len(len);
        }
        let dst: &mut [T] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut T, len) };
        if len > 0 {
            src.copy_to_host_sync(dst)?;
        }
        let mut out = std::mem::ManuallyDrop::new(out);
        let (ptr, len, cap) = (out.as_mut_ptr() as *mut T, out.len(), out.capacity());
        Ok(unsafe { Vec::from_raw_parts(ptr, len, cap) })
    }

    #[inline]
    fn dtoh_sync_copy_into<T: DeviceRepr>(
        &self,
        src: &HipSlice<T>,
        dst: &mut [T],
    ) -> DriverResult<()> {
        src.copy_to_host_sync(dst)
    }

    #[inline]
    fn record_event(&self) -> DriverResult<HipEvent> {
        let e = HipEvent::new(self.device().clone())?;
        e.record(self)?;
        Ok(e)
    }

    #[inline]
    fn wait(&self, event: &HipEvent) -> DriverResult<()> {
        self.wait_for(event)
    }

    #[inline]
    fn join(&self, other: &Arc<HipStream>) -> DriverResult<()> {
        let e = other.record_event()?;
        self.wait(&e)
    }
}

/// cudarc-shaped `LaunchAsync` trait adapted for [`HipFunction`].
pub trait LaunchAsync {
    /// Launch this function with `cfg` and tuple `args` on `stream`.
    fn launch_async<A: LaunchArgs>(
        &self,
        cfg: LaunchCfg,
        stream: &HipStream,
        args: A,
    ) -> DriverResult<()>;
}

impl LaunchAsync for HipFunction {
    #[inline]
    fn launch_async<A: LaunchArgs>(
        &self,
        cfg: LaunchCfg,
        stream: &HipStream,
        args: A,
    ) -> DriverResult<()> {
        self.launch(cfg, stream, args)
    }
}

/// Low-level `result` utilities mirroring `cudarc_compat::result`.
pub mod result {
    /// Device-attribute and count queries.
    pub mod device {
        use iron_rocm_sys::hip as ihip;

        /// Query a HIP device attribute by device handle.
        pub fn get_attribute(
            attr: ihip::HipDeviceAttribute,
            device: ihip::HipDevice,
        ) -> Result<i32, ihip::HipResult> {
            let fns = ihip::fns().map_err(|_| ihip::HipResult::ErrorNotInitialized)?;
            let mut val: std::os::raw::c_int = 0;
            let r = unsafe { (fns.hipDeviceGetAttribute)(&mut val, attr, device) };
            if r.is_ok() {
                Ok(val)
            } else {
                Err(r)
            }
        }

        /// Query total HIP device count.
        pub fn get_count() -> Result<i32, ihip::HipResult> {
            let fns = ihip::fns().map_err(|_| ihip::HipResult::ErrorNotInitialized)?;
            let mut n: std::os::raw::c_int = 0;
            let r = unsafe { (fns.hipGetDeviceCount)(&mut n) };
            if r.is_ok() {
                Ok(n)
            } else {
                Err(r)
            }
        }
    }

    /// Return `(free, total)` bytes of device memory on the current device.
    pub fn mem_get_info() -> Result<(usize, usize), iron_rocm_sys::hip::HipResult> {
        use iron_rocm_sys::hip as ihip;
        let fns = ihip::fns().map_err(|_| ihip::HipResult::ErrorNotInitialized)?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        let r = unsafe { (fns.hipMemGetInfo)(&mut free, &mut total) };
        if r.is_ok() {
            Ok((free, total))
        } else {
            Err(r)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_aliases_and_traits_resolve() {
        fn _check<T: DeviceRepr + ZeroBits>() {
            let _: Option<Arc<HipDevice>> = None;
            let _: Option<Arc<HipStream>> = None;
            let _: Option<HipSlice<T>> = None;
            let _: Option<HipView<'_, T>> = None;
            let _: Option<HipViewMut<'_, T>> = None;
            let _: Option<HipFunction> = None;
            let _: Option<HipModule> = None;
        }
        _check::<f32>();
        let co = CodeObject::from_bytes(vec![1, 2, 3]);
        assert_eq!(co.as_bytes(), &[1, 2, 3]);
    }
}
