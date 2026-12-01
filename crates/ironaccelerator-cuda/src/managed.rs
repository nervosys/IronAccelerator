//! Managed (unified) memory: one pointer valid on the host and on every
//! device, migrated on demand by the driver (`cuMemAllocManaged`), with
//! placement hints (`cuMemAdvise_v2`) and explicit migration
//! (`cuMemPrefetchAsync_v2`).
//!
//! ## Host access
//!
//! Host reads and writes of managed memory race with device work that uses
//! the same memory, and on devices without
//! `CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS` (every GPU under Windows,
//! pre-Pascal GPUs) the driver *faults* host access while the GPU is busy at
//! all. So [`ManagedBuf::host_slice`] / [`host_slice_mut`](ManagedBuf::host_slice_mut)
//! first synchronize the owning device's context, and take `&mut self` so the
//! buffer's device pointer cannot be fetched while the slice is alive.
//! What they cannot see is work other code launches concurrently (another
//! thread, another device, a raw pointer copied earlier): keep that off the
//! buffer while you hold a host slice.
//!
//! Advice and prefetch need `CONCURRENT_MANAGED_ACCESS`; without it they
//! return `CUDA_ERROR_NOT_SUPPORTED` (see [`Error::is_not_supported`]).

use crate::drv::{check, opt_sym, Device, Error, Repr, Result, Stream, ZeroBits};
use iron_cuda_sys::driver as sys;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::Arc;

/// How a new managed allocation is attached (`CUmemAttach_flags`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attach {
    /// `CU_MEM_ATTACH_GLOBAL` — accessible from any stream on any device.
    Global,
    /// `CU_MEM_ATTACH_HOST` — not accessible from device streams on devices
    /// without concurrent managed access, until re-attached.
    Host,
}

impl Attach {
    fn flags(self) -> u32 {
        match self {
            Self::Global => sys::CU_MEM_ATTACH_GLOBAL,
            Self::Host => sys::CU_MEM_ATTACH_HOST,
        }
    }
}

/// Target of a placement hint or a prefetch.
#[derive(Clone, Copy)]
pub enum ManagedLocation<'a> {
    /// A device's memory.
    Device(&'a Device),
    /// Host memory.
    Host,
}

impl ManagedLocation<'_> {
    fn to_sys(self) -> sys::CUmemLocation {
        match self {
            Self::Device(d) => sys::CUmemLocation {
                kind: sys::CUmemLocationType::Device,
                id: d.ordinal() as i32,
            },
            Self::Host => sys::CUmemLocation {
                kind: sys::CUmemLocationType::Host,
                id: 0,
            },
        }
    }
}

/// A typed managed allocation of `len` elements. Drop frees it (`cuMemFree`).
pub struct ManagedBuf<T: Repr> {
    ptr: sys::CUdeviceptr,
    len: usize,
    device: Arc<Device>,
    _t: PhantomData<T>,
}

unsafe impl<T: Repr> Send for ManagedBuf<T> {}
unsafe impl<T: Repr> Sync for ManagedBuf<T> {}

impl<T: ZeroBits> ManagedBuf<T> {
    /// Allocate `len` zeroed elements of managed memory associated with
    /// `device`. Returns `CUDA_ERROR_NOT_SUPPORTED` if the device reports no
    /// `MANAGED_MEMORY` support. Wraps `cuMemAllocManaged`.
    pub fn alloc(device: Arc<Device>, len: usize, attach: Attach) -> Result<Self> {
        const OP: &str = "cuMemAllocManaged";
        let bytes =
            len.checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| Error::Precondition {
                    op: OP,
                    msg: "size overflow".into(),
                })?;
        if device.attribute(sys::CUdevice_attribute::ManagedMemory)? == 0 {
            return Err(Error::not_supported(OP));
        }
        let mut me = Self {
            ptr: 0,
            len,
            device,
            _t: PhantomData,
        };
        if bytes == 0 {
            return Ok(me);
        }
        me.device.bind()?;
        let d = me.device.drv();
        unsafe {
            check(
                OP,
                (d.cuMemAllocManaged)(&mut me.ptr, bytes, attach.flags()),
            )?
        };

        // Zero it so every element is a valid `T` before any host read.
        match attach {
            // Globally attached: zero on the device (legal on every
            // platform), then wait so the fill is complete before anything
            // else can observe the buffer.
            Attach::Global => unsafe {
                let legacy = sys::CUstream::default();
                check(
                    "cuMemsetD8Async",
                    (d.cuMemsetD8Async)(me.ptr, 0, bytes, legacy),
                )?;
                check("cuStreamSynchronize", (d.cuStreamSynchronize)(legacy))?;
            },
            // Host-attached: devices without concurrent access may not touch
            // it, but the host always may — and nothing else has it yet.
            Attach::Host => unsafe {
                std::ptr::write_bytes(me.ptr as usize as *mut u8, 0, bytes);
            },
        }
        Ok(me)
    }
}

impl<T: Repr> ManagedBuf<T> {
    /// Device pointer (equally valid as a host address).
    #[inline]
    pub fn device_ptr(&self) -> sys::CUdeviceptr {
        self.ptr
    }
    /// Number of elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    /// `true` if the buffer has no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Size in bytes.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
    /// Device the allocation is associated with.
    #[inline]
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// Wait for the device, then borrow the buffer from the host. See the
    /// [module docs](self) for what the synchronization does and does not
    /// cover.
    pub fn host_slice(&mut self) -> Result<&[T]> {
        self.device.synchronize()?;
        Ok(unsafe { self.host_slice_unchecked() })
    }

    /// Wait for the device, then borrow the buffer mutably from the host.
    pub fn host_slice_mut(&mut self) -> Result<&mut [T]> {
        self.device.synchronize()?;
        Ok(unsafe { self.host_slice_mut_unchecked() })
    }

    /// Borrow the buffer from the host without synchronizing.
    ///
    /// # Safety
    /// No device work may read or write the buffer while the slice lives,
    /// and on devices without concurrent managed access the GPU must be idle.
    pub unsafe fn host_slice_unchecked(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        std::slice::from_raw_parts(self.ptr as usize as *const T, self.len)
    }

    /// Mutable form of [`host_slice_unchecked`](Self::host_slice_unchecked).
    ///
    /// # Safety
    /// As for [`host_slice_unchecked`](Self::host_slice_unchecked).
    pub unsafe fn host_slice_mut_unchecked(&mut self) -> &mut [T] {
        if self.len == 0 {
            return &mut [];
        }
        std::slice::from_raw_parts_mut(self.ptr as usize as *mut T, self.len)
    }

    fn require_concurrent(&self, op: &'static str, loc: ManagedLocation<'_>) -> Result<()> {
        let ok = |d: &Device| {
            d.attribute(sys::CUdevice_attribute::ConcurrentManagedAccess)
                .unwrap_or(0)
                != 0
        };
        let target_ok = match loc {
            ManagedLocation::Device(d) => ok(d),
            ManagedLocation::Host => true,
        };
        if ok(&self.device) && target_ok {
            Ok(())
        } else {
            Err(Error::not_supported(op))
        }
    }

    /// Give the driver a placement hint for the whole buffer. Wraps
    /// `cuMemAdvise_v2`.
    pub fn advise(&self, advice: sys::CUmem_advise, location: ManagedLocation<'_>) -> Result<()> {
        const OP: &str = "cuMemAdvise_v2";
        self.require_concurrent(OP, location)?;
        if self.len == 0 {
            return Ok(());
        }
        let f = opt_sym(OP, self.device.drv().cuMemAdvise_v2)?;
        self.device.bind()?;
        unsafe { check(OP, f(self.ptr, self.byte_len(), advice, location.to_sys())) }
    }

    /// Migrate the whole buffer to `location`, ordered on `stream`. Wraps
    /// `cuMemPrefetchAsync_v2`.
    pub fn prefetch_to(&self, location: ManagedLocation<'_>, stream: &Stream) -> Result<()> {
        const OP: &str = "cuMemPrefetchAsync_v2";
        self.require_concurrent(OP, location)?;
        if self.len == 0 {
            return Ok(());
        }
        let f = opt_sym(OP, self.device.drv().cuMemPrefetchAsync_v2)?;
        unsafe {
            check(
                OP,
                f(
                    self.ptr,
                    self.byte_len(),
                    location.to_sys(),
                    0,
                    stream.raw(),
                ),
            )
        }
    }

    /// Read one scalar range attribute over the whole buffer. Wraps
    /// `cuMemRangeGetAttribute`. Every attribute except
    /// [`AccessedBy`](sys::CUmem_range_attribute::AccessedBy) (use
    /// [`accessed_by`](Self::accessed_by)) is a single `int`.
    pub fn range_attribute(&self, attr: sys::CUmem_range_attribute) -> Result<i32> {
        const OP: &str = "cuMemRangeGetAttribute";
        if attr == sys::CUmem_range_attribute::AccessedBy {
            return Err(Error::Precondition {
                op: OP,
                msg: "AccessedBy is an array; use accessed_by()".into(),
            });
        }
        let mut v: i32 = 0;
        self.range_get(attr, &mut v as *mut i32 as *mut c_void, 4)?;
        Ok(v)
    }

    /// `true` if the whole buffer has the read-mostly advice set.
    pub fn read_mostly(&self) -> Result<bool> {
        self.range_attribute(sys::CUmem_range_attribute::ReadMostly)
            .map(|v| v != 0)
    }

    /// Preferred location: a device ordinal, [`sys::CU_DEVICE_CPU`], or
    /// [`sys::CU_DEVICE_INVALID`] if none / not uniform over the buffer.
    pub fn preferred_location(&self) -> Result<i32> {
        self.range_attribute(sys::CUmem_range_attribute::PreferredLocation)
    }

    /// Last prefetch target: a device ordinal, [`sys::CU_DEVICE_CPU`], or
    /// [`sys::CU_DEVICE_INVALID`].
    pub fn last_prefetch_location(&self) -> Result<i32> {
        self.range_attribute(sys::CUmem_range_attribute::LastPrefetchLocation)
    }

    /// Devices with the accessed-by advice set over the whole buffer.
    pub fn accessed_by(&self) -> Result<Vec<i32>> {
        let n = Device::count()?.max(1) as usize;
        let mut v = vec![sys::CU_DEVICE_INVALID; n];
        self.range_get(
            sys::CUmem_range_attribute::AccessedBy,
            v.as_mut_ptr() as *mut c_void,
            n * 4,
        )?;
        v.retain(|&d| d != sys::CU_DEVICE_INVALID);
        Ok(v)
    }

    fn range_get(
        &self,
        attr: sys::CUmem_range_attribute,
        data: *mut c_void,
        size: usize,
    ) -> Result<()> {
        const OP: &str = "cuMemRangeGetAttribute";
        if self.len == 0 {
            return Err(Error::Precondition {
                op: OP,
                msg: "empty buffer has no range".into(),
            });
        }
        unsafe {
            check(
                OP,
                (self.device.drv().cuMemRangeGetAttribute)(
                    data,
                    size,
                    attr,
                    self.ptr,
                    self.byte_len(),
                ),
            )
        }
    }
}

impl<T: Repr> Drop for ManagedBuf<T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.device.drv().cuMemFree_v2)(self.ptr);
            }
        }
    }
}
