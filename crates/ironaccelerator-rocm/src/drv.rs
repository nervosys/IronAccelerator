//! Safe HIP driver layer. Parity with `ironaccelerator_cuda::drv`, minus the
//! primary-context dance: HIP manages a per-thread current device implicitly.

use iron_rocm_sys::hip as sys;
use iron_rocm_sys::hip::{HipDevice, HipDeviceptr, HipEvent, HipFunction, HipModule, HipStream};
use iron_rocm_sys::loader::LoadError;
use std::ffi::{c_char, c_void, CString};
use std::marker::PhantomData;
use std::sync::{Arc, OnceLock};

// ── error helpers ──────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
/// Errors from the safe HIP driver layer.
pub enum Error {
    /// The HIP runtime library could not be loaded.
    NotAvailable {
        /// Name of the library that failed to load.
        lib: &'static str,
        /// Loader error text.
        detail: String,
    },
    /// A HIP call returned a non-success code.
    Driver {
        /// Name of the HIP call that failed.
        op: &'static str,
        /// Raw `hipError_t` returned by the call.
        code: sys::HipResult,
    },
    /// A caller-side precondition was violated before any HIP call.
    Precondition {
        /// Name of the operation that was rejected.
        op: &'static str,
        /// Human-readable reason.
        msg: String,
    },
}

impl Error {
    #[inline]
    /// Name of the operation that produced this error.
    pub fn op(&self) -> &'static str {
        match self {
            Self::NotAvailable { .. } => "load",
            Self::Driver { op, .. } => op,
            Self::Precondition { op, .. } => op,
        }
    }
    #[inline]
    /// Numeric code: -1 unavailable, -2 precondition, otherwise the `hipError_t` value.
    pub fn numeric(&self) -> i64 {
        match self {
            Self::NotAvailable { .. } => -1,
            Self::Driver { code, .. } => code.raw() as i64,
            Self::Precondition { .. } => -2,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAvailable { lib, detail } => write!(f, "{lib} not available: {detail}"),
            Self::Driver { op, code } => write!(f, "{op}: HIP error {code:?}"),
            Self::Precondition { op, msg } => write!(f, "{op}: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<&LoadError> for Error {
    fn from(e: &LoadError) -> Self {
        Error::NotAvailable {
            lib: "hip",
            detail: format!("{e}"),
        }
    }
}

/// Result alias for HIP driver operations.
pub type Result<T> = std::result::Result<T, Error>;

#[inline(always)]
fn hip() -> Result<&'static sys::HipFns> {
    sys::fns().map_err(hip_load_err)
}

#[cold]
#[inline(never)]
fn hip_load_err(e: &'static LoadError) -> Error {
    Error::NotAvailable {
        lib: "hip",
        detail: format!("{e}"),
    }
}

#[inline(always)]
fn check(op: &'static str, r: sys::HipResult) -> Result<()> {
    if r.is_ok() {
        Ok(())
    } else {
        check_err(op, r)
    }
}

#[cold]
#[inline(never)]
fn check_err(op: &'static str, r: sys::HipResult) -> Result<()> {
    Err(Error::Driver { op, code: r })
}

#[cold]
#[inline(never)]
fn alloc_overflow() -> Error {
    Error::Precondition {
        op: "DeviceBuf::alloc",
        msg: "size overflow".into(),
    }
}

static INIT: OnceLock<Result<()>> = OnceLock::new();
fn ensure_init() -> Result<()> {
    INIT.get_or_init(|| unsafe {
        let f = hip()?;
        check("hipInit", (f.hipInit)(0))
    })
    .clone()
}

// ── Device ─────────────────────────────────────────────────────────────────

/// An opened HIP device. Device-scoped calls rely on [`Device::bind`].
pub struct Device {
    ordinal: i32,
    device: HipDevice,
    /// Cached driver function table — set at construction so every method on
    /// `Device` / `Stream` / `Event` skips the AtomicPtr load.
    drv: &'static sys::HipFns,
}

impl Device {
    /// Initialises HIP and opens the device at `ordinal` via `hipDeviceGet`.
    pub fn open(ordinal: u32) -> Result<Arc<Self>> {
        ensure_init()?;
        let f = hip()?;
        let mut d: HipDevice = 0;
        unsafe {
            check("hipDeviceGet", (f.hipDeviceGet)(&mut d, ordinal as i32))?;
        }
        unsafe {
            check("hipSetDevice", (f.hipSetDevice)(ordinal as i32))?;
        }
        Ok(Arc::new(Self {
            ordinal: ordinal as i32,
            device: d,
            drv: f,
        }))
    }

    /// Returns the number of HIP devices via `hipGetDeviceCount`.
    pub fn count() -> Result<u32> {
        ensure_init()?;
        let f = hip()?;
        let mut n: i32 = 0;
        unsafe {
            check("hipGetDeviceCount", (f.hipGetDeviceCount)(&mut n))?;
        }
        Ok(n.max(0) as u32)
    }

    #[inline]
    /// Returns the device ordinal.
    pub fn ordinal(&self) -> u32 {
        self.ordinal as u32
    }
    #[inline]
    /// Returns the raw `hipDevice_t` handle.
    pub fn raw(&self) -> HipDevice {
        self.device
    }

    #[inline]
    /// Returns the cached HIP function-pointer table for this device.
    pub fn drv(&self) -> &'static sys::HipFns {
        self.drv
    }

    /// Blocks until all work on this device completes via `hipDeviceSynchronize`.
    pub fn synchronize(&self) -> Result<()> {
        self.bind()?;
        unsafe { check("hipDeviceSynchronize", (self.drv.hipDeviceSynchronize)()) }
    }

    /// Returns `(free_bytes, total_bytes)` of device memory via `hipMemGetInfo`.
    pub fn mem_get_info(&self) -> Result<(usize, usize)> {
        self.bind()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        unsafe {
            check(
                "hipMemGetInfo",
                (self.drv.hipMemGetInfo)(&mut free, &mut total),
            )?;
        }
        Ok((free, total))
    }

    #[inline]
    /// Makes this device current on the calling thread via `hipSetDevice`.
    pub fn bind(&self) -> Result<()> {
        unsafe { check("hipSetDevice", (self.drv.hipSetDevice)(self.ordinal)) }
    }

    /// Returns the device name via `hipDeviceGetName`.
    pub fn name(&self) -> Result<String> {
        let mut buf = vec![0 as c_char; 256];
        unsafe {
            check(
                "hipDeviceGetName",
                (self.drv.hipDeviceGetName)(buf.as_mut_ptr(), buf.len() as i32, self.device),
            )?;
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let bytes: Vec<u8> = buf[..end]
            .iter()
            .map(|&b| u8::from_ne_bytes(b.to_ne_bytes()))
            .collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    #[inline]
    /// Queries a device attribute via `hipDeviceGetAttribute`.
    pub fn attribute(&self, attr: sys::HipDeviceAttribute) -> Result<i32> {
        let mut v: i32 = 0;
        unsafe {
            check(
                "hipDeviceGetAttribute",
                (self.drv.hipDeviceGetAttribute)(&mut v, attr, self.device),
            )?;
        }
        Ok(v)
    }

    /// Returns total device memory in bytes via `hipDeviceTotalMem`.
    pub fn total_mem(&self) -> Result<usize> {
        let mut b: usize = 0;
        unsafe {
            check(
                "hipDeviceTotalMem",
                (self.drv.hipDeviceTotalMem)(&mut b, self.device),
            )?;
        }
        Ok(b)
    }

    /// Returns the `(major, minor)` compute capability from the two `ComputeCapability` attributes.
    pub fn compute_capability(&self) -> Result<(u32, u32)> {
        let maj = self.attribute(sys::HipDeviceAttribute::ComputeCapabilityMajor)? as u32;
        let min = self.attribute(sys::HipDeviceAttribute::ComputeCapabilityMinor)? as u32;
        Ok((maj, min))
    }

    /// Returns whether this device can access `other` directly via `hipDeviceCanAccessPeer`.
    pub fn can_access_peer(&self, other: &Device) -> Result<bool> {
        let mut v: i32 = 0;
        unsafe {
            check(
                "hipDeviceCanAccessPeer",
                (self.drv.hipDeviceCanAccessPeer)(&mut v, self.device, other.device),
            )?;
        }
        Ok(v != 0)
    }
}

unsafe impl Send for Device {}
unsafe impl Sync for Device {}

// ── Stream ─────────────────────────────────────────────────────────────────

/// Stream scheduling priority. Mirrors `ironaccelerator_cuda::drv::Priority`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Priority {
    /// Highest scheduling priority supported by the device.
    High,
    /// Default scheduling priority (0).
    #[default]
    Normal,
    /// Lowest scheduling priority supported by the device.
    Low,
}

/// A non-blocking HIP stream (`hipStreamCreateWithPriority`) bound to a device.
pub struct Stream {
    device: Arc<Device>,
    handle: HipStream,
    drv: &'static sys::HipFns,
}

impl Stream {
    /// Creates a non-blocking stream on `device` with normal priority.
    pub fn new(device: Arc<Device>) -> Result<Arc<Self>> {
        Self::with_priority(device, Priority::Normal)
    }

    /// Creates a non-blocking stream on `device` with the requested [`Priority`].
    pub fn with_priority(device: Arc<Device>, priority: Priority) -> Result<Arc<Self>> {
        device.bind()?;
        let f = device.drv;
        let prio = match priority {
            Priority::Normal => 0,
            Priority::High | Priority::Low => {
                let mut least: i32 = 0;
                let mut greatest: i32 = 0;
                unsafe {
                    check(
                        "hipDeviceGetStreamPriorityRange",
                        (f.hipDeviceGetStreamPriorityRange)(&mut least, &mut greatest),
                    )?;
                }
                match priority {
                    Priority::High => greatest,
                    Priority::Low => least,
                    Priority::Normal => 0,
                }
            }
        };
        let mut h = HipStream::default();
        unsafe {
            check(
                "hipStreamCreateWithPriority",
                (f.hipStreamCreateWithPriority)(&mut h, sys::HIP_STREAM_NON_BLOCKING, prio),
            )?;
        }
        Ok(Arc::new(Self {
            device,
            handle: h,
            drv: f,
        }))
    }

    #[inline]
    /// Returns the device this stream runs on.
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }
    #[inline]
    /// Returns the raw `hipStream_t` handle.
    pub fn raw(&self) -> HipStream {
        self.handle
    }

    #[inline]
    /// Blocks until queued work on this stream completes via `hipStreamSynchronize`.
    pub fn synchronize(&self) -> Result<()> {
        unsafe {
            check(
                "hipStreamSynchronize",
                (self.drv.hipStreamSynchronize)(self.handle),
            )
        }
    }

    #[inline]
    /// Makes subsequent work on this stream wait for `event` via `hipStreamWaitEvent`.
    pub fn wait_for(&self, event: &Event) -> Result<()> {
        unsafe {
            check(
                "hipStreamWaitEvent",
                (self.drv.hipStreamWaitEvent)(self.handle, event.handle, 0),
            )
        }
    }
}

unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Drop for Stream {
    #[inline]
    fn drop(&mut self) {
        unsafe {
            let _ = (self.drv.hipStreamDestroy)(self.handle);
        }
    }
}

// ── Event ──────────────────────────────────────────────────────────────────

/// A HIP event (`hipEventCreateWithFlags`) bound to a device.
pub struct Event {
    _device: Arc<Device>,
    handle: HipEvent,
    timing: bool,
    drv: &'static sys::HipFns,
}

impl Event {
    /// Creates an event with timing disabled.
    pub fn new(device: Arc<Device>) -> Result<Self> {
        Self::new_flags(device, sys::HIP_EVENT_DISABLE_TIMING, false)
    }

    /// Creates an event with timing enabled, for use with [`Event::elapsed_ms`].
    pub fn new_timing(device: Arc<Device>) -> Result<Self> {
        Self::new_flags(device, 0, true)
    }

    fn new_flags(device: Arc<Device>, flags: u32, timing: bool) -> Result<Self> {
        device.bind()?;
        let f = device.drv;
        let mut h = HipEvent::default();
        unsafe {
            check(
                "hipEventCreateWithFlags",
                (f.hipEventCreateWithFlags)(&mut h, flags),
            )?;
        }
        Ok(Self {
            _device: device,
            handle: h,
            timing,
            drv: f,
        })
    }

    #[inline]
    /// Records this event on `stream` via `hipEventRecord`.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        unsafe {
            check(
                "hipEventRecord",
                (self.drv.hipEventRecord)(self.handle, stream.handle),
            )
        }
    }

    #[inline]
    /// Blocks until this event completes via `hipEventSynchronize`.
    pub fn synchronize(&self) -> Result<()> {
        unsafe {
            check(
                "hipEventSynchronize",
                (self.drv.hipEventSynchronize)(self.handle),
            )
        }
    }

    /// Returns the milliseconds between two timing events via `hipEventElapsedTime`. Errors if either lacks timing.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32> {
        if !start.timing || !end.timing {
            return Err(Error::Precondition {
                op: "Event::elapsed_ms",
                msg: "both events must be created with timing enabled".into(),
            });
        }
        let mut ms: f32 = 0.0;
        unsafe {
            check(
                "hipEventElapsedTime",
                (start.drv.hipEventElapsedTime)(&mut ms, start.handle, end.handle),
            )?;
        }
        Ok(ms)
    }
}

impl Drop for Event {
    #[inline]
    fn drop(&mut self) {
        unsafe {
            let _ = (self.drv.hipEventDestroy)(self.handle);
        }
    }
}

unsafe impl Send for Event {}
unsafe impl Sync for Event {}

// ── DeviceBuf ──────────────────────────────────────────────────────────────

/// Marker for plain element types that may live in device memory.
pub trait Repr: Copy + Send + Sync + 'static {}
impl Repr for u8 {}
impl Repr for u16 {}
impl Repr for u32 {}
impl Repr for u64 {}
impl Repr for i8 {}
impl Repr for i16 {}
impl Repr for i32 {}
impl Repr for i64 {}
impl Repr for f32 {}
impl Repr for f64 {}

/// Marker for [`Repr`] types for which an all-zero bit pattern is valid.
pub trait ZeroBits: Repr {}
impl ZeroBits for u8 {}
impl ZeroBits for u16 {}
impl ZeroBits for u32 {}
impl ZeroBits for u64 {}
impl ZeroBits for i8 {}
impl ZeroBits for i16 {}
impl ZeroBits for i32 {}
impl ZeroBits for i64 {}
impl ZeroBits for f32 {}
impl ZeroBits for f64 {}

/// Typed device allocation backed by `hipMallocAsync` on a stream.
pub struct DeviceBuf<T: Repr> {
    stream: Arc<Stream>,
    ptr: HipDeviceptr,
    len: usize,
    capacity_bytes: usize,
    _m: PhantomData<T>,
}

impl<T: Repr> DeviceBuf<T> {
    #[inline]
    /// Allocates `len` elements via `hipMallocAsync`. A zero length allocates nothing.
    pub fn alloc(stream: Arc<Stream>, len: usize) -> Result<Self> {
        if len == 0 {
            return Ok(Self {
                stream,
                ptr: 0,
                len: 0,
                capacity_bytes: 0,
                _m: PhantomData,
            });
        }
        // Cold-path the overflow error so the success path stays alloc-free.
        let Some(bytes) = len.checked_mul(std::mem::size_of::<T>()) else {
            return Err(alloc_overflow());
        };
        let mut raw: *mut c_void = std::ptr::null_mut();
        unsafe {
            check(
                "hipMallocAsync",
                (stream.drv.hipMallocAsync)(&mut raw, bytes, stream.handle),
            )?;
        }
        Ok(Self {
            stream,
            ptr: raw as HipDeviceptr,
            len,
            capacity_bytes: bytes,
            _m: PhantomData,
        })
    }

    /// Allocates `len` zero-initialised elements via `hipMallocAsync` + `hipMemsetAsync`.
    #[inline]
    pub fn alloc_zeros(stream: Arc<Stream>, len: usize) -> Result<Self>
    where
        T: ZeroBits,
    {
        let mut buf = Self::alloc(stream, len)?;
        buf.zero_in_place()?;
        Ok(buf)
    }

    /// Allocates a device buffer sized to `src` and queues an async host-to-device copy.
    #[inline]
    pub fn from_host(stream: Arc<Stream>, src: &[T]) -> Result<Self> {
        let mut buf = Self::alloc(stream, src.len())?;
        buf.copy_from_host(src)?;
        Ok(buf)
    }

    /// Zeroes all elements in place on the owning stream via `hipMemsetAsync`.
    #[inline]
    pub fn zero_in_place(&mut self) -> Result<()>
    where
        T: ZeroBits,
    {
        if self.len == 0 {
            return Ok(());
        }
        let bytes = self.len * std::mem::size_of::<T>();
        unsafe {
            check(
                "hipMemsetAsync",
                (self.stream.drv.hipMemsetAsync)(
                    self.ptr as *mut c_void,
                    0,
                    bytes,
                    self.stream.handle,
                ),
            )
        }
    }

    /// Construct a `DeviceBuf` from a raw device pointer owned by the caller.
    ///
    /// # Safety
    /// `ptr` must be a valid device allocation on `stream` of at least
    /// `capacity_bytes` bytes (and `len * size_of::<T>() <= capacity_bytes`),
    /// which may be freed with `hipFreeAsync` when dropped.
    #[inline]
    pub unsafe fn from_raw_parts(
        stream: Arc<Stream>,
        ptr: HipDeviceptr,
        len: usize,
        capacity_bytes: usize,
    ) -> Self {
        Self {
            stream,
            ptr,
            len,
            capacity_bytes,
            _m: PhantomData,
        }
    }

    /// Detach the raw device pointer so `Drop` skips `hipFreeAsync` while still
    /// releasing the inner `Arc<Stream>`. Used by [`crate::pool::MemPool`].
    ///
    /// # Safety
    /// Caller takes ownership of freeing the returned pointer on `self.stream()`.
    #[inline]
    pub unsafe fn detach_ptr(&mut self) -> HipDeviceptr {
        let p = self.ptr;
        self.ptr = 0;
        self.len = 0;
        self.capacity_bytes = 0;
        p
    }

    /// Shrink the logical element count without reallocating. Panics if
    /// `new_len * size_of::<T>() > self.capacity_bytes()`.
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        assert!(
            new_len.saturating_mul(std::mem::size_of::<T>()) <= self.capacity_bytes,
            "truncate length exceeds buffer capacity"
        );
        self.len = new_len;
    }

    #[inline]
    /// Backing allocation capacity in bytes (may exceed [`Self::byte_len`] for pooled buffers).
    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    #[inline]
    /// Copies `src` to the device via `hipMemcpyHtoDAsync`. `src.len()` must equal the buffer length.
    pub fn copy_from_host(&mut self, src: &[T]) -> Result<()> {
        if src.len() != self.len {
            return Err(Error::Precondition {
                op: "DeviceBuf::copy_from_host",
                msg: format!("length mismatch: dst={} src={}", self.len, src.len()),
            });
        }
        if self.len == 0 {
            return Ok(());
        }
        let bytes = self.len * std::mem::size_of::<T>();
        unsafe {
            check(
                "hipMemcpyHtoDAsync",
                (self.stream.drv.hipMemcpyHtoDAsync)(
                    self.ptr,
                    src.as_ptr() as *const c_void,
                    bytes,
                    self.stream.handle,
                ),
            )
        }
    }

    #[inline]
    /// Copies `src` to the device and synchronises the stream before returning.
    pub fn copy_from_host_sync(&mut self, src: &[T]) -> Result<()> {
        self.copy_from_host(src)?;
        self.stream.synchronize()
    }

    #[inline]
    /// Copies the device buffer into `dst` via `hipMemcpyDtoHAsync`. `dst.len()` must equal the buffer length.
    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<()> {
        if dst.len() != self.len {
            return Err(Error::Precondition {
                op: "DeviceBuf::copy_to_host",
                msg: format!("length mismatch: src={} dst={}", self.len, dst.len()),
            });
        }
        if self.len == 0 {
            return Ok(());
        }
        let bytes = self.len * std::mem::size_of::<T>();
        unsafe {
            check(
                "hipMemcpyDtoHAsync",
                (self.stream.drv.hipMemcpyDtoHAsync)(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    bytes,
                    self.stream.handle,
                ),
            )
        }
    }

    #[inline]
    /// Copies the device buffer into `dst` and synchronises the stream before returning.
    pub fn copy_to_host_sync(&self, dst: &mut [T]) -> Result<()> {
        self.copy_to_host(dst)?;
        self.stream.synchronize()
    }

    /// Allocates a new device buffer on the same stream and queues a D2D copy.
    pub fn try_clone(&self) -> Result<Self> {
        let dst = Self::alloc(self.stream.clone(), self.len)?;
        if self.len > 0 {
            let bytes = self.byte_len();
            unsafe {
                check(
                    "hipMemcpyDtoDAsync",
                    (self.stream.drv.hipMemcpyDtoDAsync)(
                        dst.ptr,
                        self.ptr,
                        bytes,
                        self.stream.handle,
                    ),
                )?;
            }
        }
        Ok(dst)
    }

    /// Immutable borrowed view over the whole buffer.
    #[inline]
    pub fn view(&self) -> DeviceView<'_, T> {
        DeviceView {
            ptr: self.ptr,
            len: self.len,
            _m: PhantomData,
        }
    }

    /// Mutable borrowed view over the whole buffer.
    #[inline]
    pub fn view_mut(&mut self) -> DeviceViewMut<'_, T> {
        DeviceViewMut {
            ptr: self.ptr,
            len: self.len,
            _m: PhantomData,
        }
    }

    /// Immutable sub-slice view over `range`. Panics if out of bounds.
    #[inline]
    pub fn slice(&self, range: std::ops::Range<usize>) -> DeviceView<'_, T> {
        assert!(
            range.start <= range.end && range.end <= self.len,
            "DeviceBuf::slice out of bounds: {:?} for len {}",
            range,
            self.len
        );
        let offset = (range.start * std::mem::size_of::<T>()) as HipDeviceptr;
        DeviceView {
            ptr: self.ptr.wrapping_add(offset),
            len: range.end - range.start,
            _m: PhantomData,
        }
    }

    /// Mutable sub-slice view over `range`. Panics if out of bounds.
    #[inline]
    pub fn slice_mut(&mut self, range: std::ops::Range<usize>) -> DeviceViewMut<'_, T> {
        assert!(
            range.start <= range.end && range.end <= self.len,
            "DeviceBuf::slice_mut out of bounds: {:?} for len {}",
            range,
            self.len
        );
        let offset = (range.start * std::mem::size_of::<T>()) as HipDeviceptr;
        DeviceViewMut {
            ptr: self.ptr.wrapping_add(offset),
            len: range.end - range.start,
            _m: PhantomData,
        }
    }

    #[inline]
    /// Returns the element count.
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline]
    /// Returns `true` if the buffer holds no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    /// Returns the size in bytes.
    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
    #[inline]
    /// Alias for [`Self::byte_len`] matching cudarc's `CudaSlice::num_bytes`.
    pub fn num_bytes(&self) -> usize {
        self.byte_len()
    }
    #[inline]
    /// Returns the ordinal of the device this buffer lives on.
    pub fn ordinal(&self) -> u32 {
        self.stream.device.ordinal()
    }
    #[inline]
    /// Returns the raw device pointer.
    pub fn device_ptr(&self) -> HipDeviceptr {
        self.ptr
    }
    #[inline]
    /// Returns the stream this buffer is allocated on.
    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }
}

impl<T: Repr> Drop for DeviceBuf<T> {
    #[inline]
    fn drop(&mut self) {
        if self.ptr == 0 {
            return;
        }
        unsafe {
            let _ = (self.stream.drv.hipFreeAsync)(self.ptr as *mut c_void, self.stream.handle);
        }
    }
}

unsafe impl<T: Repr> Send for DeviceBuf<T> {}
unsafe impl<T: Repr> Sync for DeviceBuf<T> {}

/// Immutable borrowed sub-slice of a [`DeviceBuf`].
#[derive(Copy, Clone)]
pub struct DeviceView<'a, T: Repr> {
    ptr: HipDeviceptr,
    len: usize,
    _m: PhantomData<&'a [T]>,
}

impl<'a, T: Repr> DeviceView<'a, T> {
    /// Raw device pointer to the start of this view.
    #[inline]
    pub fn device_ptr(&self) -> HipDeviceptr {
        self.ptr
    }
    /// Element count.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    /// Returns `true` if the view is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Size in bytes.
    #[inline]
    pub fn num_bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
}

unsafe impl<'a, T: Repr> Send for DeviceView<'a, T> {}
unsafe impl<'a, T: Repr> Sync for DeviceView<'a, T> {}

/// Mutable borrowed sub-slice of a [`DeviceBuf`].
pub struct DeviceViewMut<'a, T: Repr> {
    ptr: HipDeviceptr,
    len: usize,
    _m: PhantomData<&'a mut [T]>,
}

impl<'a, T: Repr> DeviceViewMut<'a, T> {
    /// Raw device pointer to the start of this view.
    #[inline]
    pub fn device_ptr(&self) -> HipDeviceptr {
        self.ptr
    }
    /// Element count.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    /// Returns `true` if the view is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Size in bytes.
    #[inline]
    pub fn num_bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
}

unsafe impl<'a, T: Repr> Send for DeviceViewMut<'a, T> {}
unsafe impl<'a, T: Repr> Sync for DeviceViewMut<'a, T> {}

// ── Module + kernel launch ─────────────────────────────────────────────────

/// A loaded HIP module (`hipModuleLoadData`). Unloaded on drop.
pub struct Module {
    _device: Arc<Device>,
    handle: HipModule,
    drv: &'static sys::HipFns,
}

impl Module {
    /// Loads a code object from `image` via `hipModuleLoadData`.
    pub fn load(device: Arc<Device>, image: &[u8]) -> Result<Arc<Self>> {
        device.bind()?;
        let f = device.drv;
        let mut h = HipModule::default();
        unsafe {
            check(
                "hipModuleLoadData",
                (f.hipModuleLoadData)(&mut h, image.as_ptr() as *const c_void),
            )?;
        }
        Ok(Arc::new(Self {
            _device: device,
            handle: h,
            drv: f,
        }))
    }

    /// Looks up the kernel `name` via `hipModuleGetFunction`.
    pub fn function(self: &Arc<Self>, name: &str) -> Result<Function> {
        let cname = CString::new(name).map_err(|_| Error::Precondition {
            op: "Module::function",
            msg: "name contains NUL".into(),
        })?;
        let mut fun = HipFunction::default();
        unsafe {
            check(
                "hipModuleGetFunction",
                (self.drv.hipModuleGetFunction)(&mut fun, self.handle, cname.as_ptr()),
            )?;
        }
        Ok(Function {
            _module: self.clone(),
            handle: fun,
            drv: self.drv,
        })
    }
}

impl Drop for Module {
    #[inline]
    fn drop(&mut self) {
        unsafe {
            let _ = (self.drv.hipModuleUnload)(self.handle);
        }
    }
}

unsafe impl Send for Module {}
unsafe impl Sync for Module {}

/// A kernel handle from a [`Module`], launchable via `hipModuleLaunchKernel`.
#[derive(Clone)]
pub struct Function {
    _module: Arc<Module>,
    handle: HipFunction,
    drv: &'static sys::HipFns,
}

/// A value that can be passed as an argument to a HIP kernel launch.
pub trait KernelArg {
    /// Returns a pointer to the argument value as expected by `hipModuleLaunchKernel`.
    fn as_kernel_arg(&mut self) -> *mut c_void;
}

impl<T: Repr> KernelArg for DeviceBuf<T> {
    #[inline]
    fn as_kernel_arg(&mut self) -> *mut c_void {
        &mut self.ptr as *mut HipDeviceptr as *mut c_void
    }
}
impl<T: Repr> KernelArg for &DeviceBuf<T> {
    #[inline]
    fn as_kernel_arg(&mut self) -> *mut c_void {
        &self.ptr as *const HipDeviceptr as *mut c_void
    }
}
impl<T: Repr> KernelArg for &mut DeviceBuf<T> {
    #[inline]
    fn as_kernel_arg(&mut self) -> *mut c_void {
        &mut self.ptr as *mut HipDeviceptr as *mut c_void
    }
}
impl<'a, T: Repr> KernelArg for DeviceView<'a, T> {
    #[inline]
    fn as_kernel_arg(&mut self) -> *mut c_void {
        &mut self.ptr as *mut HipDeviceptr as *mut c_void
    }
}
impl<'a, T: Repr> KernelArg for DeviceViewMut<'a, T> {
    #[inline]
    fn as_kernel_arg(&mut self) -> *mut c_void {
        &mut self.ptr as *mut HipDeviceptr as *mut c_void
    }
}

macro_rules! impl_scalar_kernel_arg {
    ($($ty:ty),*) => {
        $(
            impl KernelArg for $ty {
                #[inline]
                fn as_kernel_arg(&mut self) -> *mut c_void {
                    self as *mut $ty as *mut c_void
                }
            }
        )*
    };
}
impl_scalar_kernel_arg!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize, f32, f64);

/// Tuple of kernel arguments that can be marshalled into an argv array for
/// [`Function::launch`]. Implemented for tuples of arity 0..=12.
pub trait LaunchArgs {
    /// Invoke `f` with a mutable pointer to the marshalled argv array.
    fn with_argv<R>(self, f: impl FnOnce(*mut *mut c_void) -> R) -> R;
}

impl LaunchArgs for () {
    #[inline]
    fn with_argv<R>(self, f: impl FnOnce(*mut *mut c_void) -> R) -> R {
        f(std::ptr::null_mut())
    }
}

macro_rules! impl_launch_args {
    ($($name:ident : $ty:ident),+) => {
        impl<$($ty: KernelArg),+> LaunchArgs for ($($ty,)+) {
            #[inline]
            #[allow(non_snake_case)]
            fn with_argv<R>(self, f: impl FnOnce(*mut *mut c_void) -> R) -> R {
                let ($(mut $name,)+) = self;
                let mut argv: [*mut c_void; _count_idents!($($name)+)] = [
                    $($name.as_kernel_arg(),)+
                ];
                f(argv.as_mut_ptr())
            }
        }
    };
}

macro_rules! _count_idents {
    ($($id:ident)+) => { <[()]>::len(&[$(_count_idents!(@one $id)),+]) };
    (@one $id:ident) => { () };
}

impl_launch_args!(a0: A0);
impl_launch_args!(a0: A0, a1: A1);
impl_launch_args!(a0: A0, a1: A1, a2: A2);
impl_launch_args!(a0: A0, a1: A1, a2: A2, a3: A3);
impl_launch_args!(a0: A0, a1: A1, a2: A2, a3: A3, a4: A4);
impl_launch_args!(a0: A0, a1: A1, a2: A2, a3: A3, a4: A4, a5: A5);
impl_launch_args!(a0: A0, a1: A1, a2: A2, a3: A3, a4: A4, a5: A5, a6: A6);
impl_launch_args!(a0: A0, a1: A1, a2: A2, a3: A3, a4: A4, a5: A5, a6: A6, a7: A7);
impl_launch_args!(a0: A0, a1: A1, a2: A2, a3: A3, a4: A4, a5: A5, a6: A6, a7: A7, a8: A8);
impl_launch_args!(a0: A0, a1: A1, a2: A2, a3: A3, a4: A4, a5: A5, a6: A6, a7: A7, a8: A8, a9: A9);
impl_launch_args!(a0: A0, a1: A1, a2: A2, a3: A3, a4: A4, a5: A5, a6: A6, a7: A7, a8: A8, a9: A9, a10: A10);
impl_launch_args!(a0: A0, a1: A1, a2: A2, a3: A3, a4: A4, a5: A5, a6: A6, a7: A7, a8: A8, a9: A9, a10: A10, a11: A11);

/// Grid, block and dynamic shared-memory configuration for a launch.
#[derive(Copy, Clone, Debug)]
pub struct LaunchCfg {
    /// Grid dimensions in blocks (x, y, z).
    pub grid: (u32, u32, u32),
    /// Block dimensions in threads (x, y, z).
    pub block: (u32, u32, u32),
    /// Dynamic shared memory per block, in bytes.
    pub shared_mem: u32,
}
impl LaunchCfg {
    /// Builds a 1-D launch with `grid` blocks of `block` threads and no shared memory.
    pub fn linear(grid: u32, block: u32) -> Self {
        Self {
            grid: (grid, 1, 1),
            block: (block, 1, 1),
            shared_mem: 0,
        }
    }
}

impl Function {
    /// Typed tuple-arg launch on `stream` via `hipModuleLaunchKernel`.
    #[inline]
    pub fn launch<A: LaunchArgs>(&self, cfg: LaunchCfg, stream: &Stream, args: A) -> Result<()> {
        args.with_argv(|argv| unsafe { self.launch_raw(cfg, stream, argv) })
    }

    /// Launch with raw pointer-to-pointer argv. Caller is responsible for
    /// building the correct argv layout (ROCm uses the same extra-params
    /// scheme as CUDA's `cuLaunchKernel`).
    ///
    /// # Safety
    /// `argv` must point to valid argument slots for the kernel.
    #[inline]
    pub unsafe fn launch_raw(
        &self,
        cfg: LaunchCfg,
        stream: &Stream,
        argv: *mut *mut c_void,
    ) -> Result<()> {
        unsafe {
            check(
                "hipModuleLaunchKernel",
                (self.drv.hipModuleLaunchKernel)(
                    self.handle,
                    cfg.grid.0,
                    cfg.grid.1,
                    cfg.grid.2,
                    cfg.block.0,
                    cfg.block.1,
                    cfg.block.2,
                    cfg.shared_mem,
                    stream.raw(),
                    argv,
                    std::ptr::null_mut(),
                ),
            )
        }
    }
}

unsafe impl Send for Function {}
unsafe impl Sync for Function {}

// ── availability probe ────────────────────────────────────────────────────

/// Returns `true` if the HIP runtime library loads.
pub fn is_available() -> bool {
    sys::is_available()
}

impl From<Error> for ironaccelerator_core::Error {
    fn from(e: Error) -> Self {
        ironaccelerator_core::Error::Backend {
            backend: ironaccelerator_core::BackendKind::Rocm,
            code: e.numeric(),
        }
    }
}
