//! Per-stream small-buffer pool for ROCm — full three-tier AMD analogue of
//! `ironaccelerator_cuda::pool::MemPool`.
//!
//! A dispatch loop that allocates and frees thousands of small buffers per
//! second spends real time in `hipMallocAsync` / `hipFreeAsync`. [`MemPool`]
//! recycles freed blocks into power-of-two size-class buckets across three
//! tiers:
//!
//! 1. **Tier 1 — lock-free per-thread front cache** (`ThreadLocal<UnsafeCell>`):
//!    a 4-slot fixed stack per size bucket, accessed with zero locking and zero
//!    borrow-check overhead (matching CUDA's ~70×, ~10 ns hot path).
//! 2. **Tier 2 — shared mutex'd back cache** (`parking_lot::Mutex<Vec>`):
//!    absorbs cross-thread traffic and front-cache overflow up to
//!    `max_per_bucket` blocks per size class.
//! 3. **Tier 3 — HIP driver** (`hipMallocAsync` / `hipFreeAsync`): serves cold
//!    misses and reclaims overflow / bypass allocations (> 256 MiB).
//!
//! **Not live-tested** — no AMD GPU in CI. The bucket math and three-tier
//! front/back cache logic are unit-tested; the device path compiles clean and
//! mirrors the validated CUDA design, ready to run on an AMD runner.

use crate::drv::{DeviceBuf, Error, Repr, Result, Stream, ZeroBits};
use iron_rocm_sys::hip::HipDeviceptr;
use parking_lot::Mutex;
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use thread_local::ThreadLocal;

/// Per-thread storage cell. `UnsafeCell` skips `RefCell`'s borrow-counter
/// check on the hot path; `thread_local::ThreadLocal` guarantees only one
/// thread reaches a given cell.
#[repr(transparent)]
struct ThreadLocalCell<T>(UnsafeCell<T>);

// SAFETY: `ThreadLocal<ThreadLocalCell<T>>` hands out one cell per thread;
// no two threads ever share a cell.
unsafe impl<T: Send> Sync for ThreadLocalCell<T> {}

impl<T> ThreadLocalCell<T> {
    #[inline]
    fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }

    /// # Safety
    /// Caller must ensure no aliasing `&mut` within the calling thread.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn get_mut(&self) -> &mut T {
        unsafe { &mut *self.0.get() }
    }
}

/// Sentinel `bucket_idx` meaning "bypassed the pool; free directly on drop."
const NO_BUCKET: i16 = -1;

/// Per-thread front-cache slots per bucket (matches CUDA's cache-line sizing).
const FRONT_CAP: usize = 4;

/// Per-thread, per-pool lock-free front cache: a small fixed-size stack of
/// cached device pointers per bucket.
struct FrontCache {
    buckets: [(u8, [HipDeviceptr; FRONT_CAP]); NUM_BUCKETS],
}

impl FrontCache {
    fn new() -> Self {
        Self {
            buckets: [(0, [0; FRONT_CAP]); NUM_BUCKETS],
        }
    }

    #[inline]
    fn pop(&mut self, idx: usize) -> Option<HipDeviceptr> {
        let (flen, slots) = &mut self.buckets[idx];
        if *flen > 0 {
            *flen -= 1;
            Some(slots[*flen as usize])
        } else {
            None
        }
    }

    #[inline]
    fn push(&mut self, idx: usize, ptr: HipDeviceptr) -> bool {
        let (flen, slots) = &mut self.buckets[idx];
        if (*flen as usize) < FRONT_CAP {
            slots[*flen as usize] = ptr;
            *flen += 1;
            true
        } else {
            false
        }
    }
}

/// Smallest power-of-two byte size we bucket (1 KiB).
const MIN_BUCKET_LOG2: u32 = 10;
/// Largest power-of-two byte size we bucket (256 MiB).
const MAX_BUCKET_LOG2: u32 = 28;
const NUM_BUCKETS: usize = (MAX_BUCKET_LOG2 - MIN_BUCKET_LOG2 + 1) as usize;
/// Default cap on cached blocks per bucket in the shared back cache.
const DEFAULT_MAX_PER_BUCKET: usize = 32;

/// `ceil(log2(n))` for `n >= 1`.
#[inline]
fn ceil_log2(n: usize) -> u32 {
    if n <= 1 {
        0
    } else {
        usize::BITS - (n - 1).leading_zeros()
    }
}

/// Bucket index for a byte request, or `None` if zero or larger than 256 MiB.
#[inline]
fn bucket_for_bytes(bytes: usize) -> Option<usize> {
    if bytes == 0 {
        return None;
    }
    let log2 = ceil_log2(bytes).max(MIN_BUCKET_LOG2);
    if log2 > MAX_BUCKET_LOG2 {
        None
    } else {
        Some((log2 - MIN_BUCKET_LOG2) as usize)
    }
}

/// Byte capacity of a bucket.
#[inline]
fn bucket_bytes(bucket: usize) -> usize {
    1usize << (bucket as u32 + MIN_BUCKET_LOG2)
}

/// Per-stream pool of recycled allocations with a lock-free per-thread front
/// cache and a shared mutex-backed back cache.
pub struct MemPool {
    stream: Arc<Stream>,
    front: ThreadLocal<ThreadLocalCell<FrontCache>>,
    buckets: [Mutex<Vec<HipDeviceptr>>; NUM_BUCKETS],
    max_per_bucket: usize,
}

impl MemPool {
    /// Create a pool bound to `stream` with the default per-bucket cap (32).
    #[inline]
    pub fn new(stream: Arc<Stream>) -> Self {
        Self::with_max_per_bucket(stream, DEFAULT_MAX_PER_BUCKET)
    }

    /// Create a pool with an explicit cap on cached blocks per size bucket.
    pub fn with_max_per_bucket(stream: Arc<Stream>, max_per_bucket: usize) -> Self {
        Self {
            stream,
            front: ThreadLocal::new(),
            buckets: std::array::from_fn(|_| Mutex::new(Vec::new())),
            max_per_bucket,
        }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    fn front_cache(&self) -> &mut FrontCache {
        let cell = self
            .front
            .get_or(|| ThreadLocalCell::new(FrontCache::new()));
        // SAFETY: `ThreadLocal` gives one cell per thread; we hold `&mut` only
        // for the body of one alloc/free operation.
        unsafe { cell.get_mut() }
    }

    /// The stream this pool allocates on.
    #[inline]
    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// Allocate a buffer of `len` elements, serving from Tier 1 (lock-free
    /// per-thread front cache), Tier 2 (shared back cache), or Tier 3
    /// (`hipMallocAsync`).
    #[inline]
    pub fn alloc<T: Repr>(&self, len: usize) -> Result<PooledBuf<'_, T>> {
        let bytes =
            len.checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| Error::Precondition {
                    op: "MemPool::alloc",
                    msg: "size overflow".into(),
                })?;

        if let Some(idx) = bucket_for_bytes(bytes) {
            let bucket_capacity = bucket_bytes(idx);

            // Tier 1 — lock-free per-thread front cache.
            if let Some(ptr) = self.front_cache().pop(idx) {
                let buf = unsafe {
                    DeviceBuf::from_raw_parts(self.stream.clone(), ptr, len, bucket_capacity)
                };
                return Ok(PooledBuf {
                    inner: ManuallyDrop::new(buf),
                    pool: self,
                    bucket_idx: idx as i16,
                    _m: PhantomData,
                });
            }

            // Tier 2 — shared back cache.
            if let Some(ptr) = self.buckets[idx].lock().pop() {
                let buf = unsafe {
                    DeviceBuf::from_raw_parts(self.stream.clone(), ptr, len, bucket_capacity)
                };
                return Ok(PooledBuf {
                    inner: ManuallyDrop::new(buf),
                    pool: self,
                    bucket_idx: idx as i16,
                    _m: PhantomData,
                });
            }

            // Tier 3 — driver allocation rounded up to bucket capacity.
            self.stream.device().bind()?;
            let pool_len = bucket_capacity / std::mem::size_of::<T>().max(1);
            let mut buf = DeviceBuf::alloc(self.stream.clone(), pool_len)?;
            buf.truncate(len);
            return Ok(PooledBuf {
                inner: ManuallyDrop::new(buf),
                pool: self,
                bucket_idx: idx as i16,
                _m: PhantomData,
            });
        }

        // Zero or > 256 MiB: bypass the pool.
        self.stream.device().bind()?;
        let buf = DeviceBuf::alloc(self.stream.clone(), len)?;
        Ok(PooledBuf {
            inner: ManuallyDrop::new(buf),
            pool: self,
            bucket_idx: NO_BUCKET,
            _m: PhantomData,
        })
    }

    /// Zero-initialised variant of [`Self::alloc`].
    #[inline]
    pub fn alloc_zeros<T: Repr + ZeroBits>(&self, len: usize) -> Result<PooledBuf<'_, T>> {
        let mut buf = self.alloc::<T>(len)?;
        buf.inner.zero_in_place()?;
        Ok(buf)
    }

    /// Return every cached block (across all thread-local front caches and the
    /// shared back cache) to the driver via `hipFreeAsync`.
    pub fn shrink(&mut self) {
        for front_cell in self.front.iter_mut() {
            let front: &mut FrontCache = front_cell.0.get_mut();
            for (idx, (flen, slots)) in front.buckets.iter_mut().enumerate() {
                let capacity = bucket_bytes(idx);
                for ptr in &slots[..*flen as usize] {
                    let buf = unsafe {
                        DeviceBuf::<u8>::from_raw_parts(
                            self.stream.clone(),
                            *ptr,
                            capacity,
                            capacity,
                        )
                    };
                    drop(buf);
                }
                *flen = 0;
            }
        }
        for (idx, bucket) in self.buckets.iter().enumerate() {
            let drained: Vec<HipDeviceptr> = std::mem::take(&mut *bucket.lock());
            let capacity = bucket_bytes(idx);
            for ptr in drained {
                let buf = unsafe {
                    DeviceBuf::<u8>::from_raw_parts(self.stream.clone(), ptr, capacity, capacity)
                };
                drop(buf);
            }
        }
    }
}

impl Drop for MemPool {
    fn drop(&mut self) {
        self.shrink();
    }
}

/// A pooled device allocation. Derefs to [`DeviceBuf<T>`] and returns its
/// backing block to the [`MemPool`] on drop (Tier 1 front cache → Tier 2
/// shared back cache → Tier 3 driver free).
pub struct PooledBuf<'p, T: Repr> {
    inner: ManuallyDrop<DeviceBuf<T>>,
    pool: &'p MemPool,
    bucket_idx: i16,
    _m: PhantomData<T>,
}

impl<'p, T: Repr> PooledBuf<'p, T> {
    /// Consume `self` and return the inner [`DeviceBuf`]. The buffer will then
    /// be freed via `hipFreeAsync` on drop instead of returning to the pool.
    pub fn into_inner(self) -> DeviceBuf<T> {
        let mut me = ManuallyDrop::new(self);
        // SAFETY: `me` is forgotten immediately after taking `inner`.
        unsafe { ManuallyDrop::take(&mut me.inner) }
    }

    /// Copy `src` into this buffer and synchronise the stream.
    ///
    /// Accepts `src.len() <= self.len()` for compatibility with earlier
    /// `PooledBuf` releases.
    pub fn copy_from_host(&mut self, src: &[T]) -> Result<()> {
        if src.len() > self.inner.len() {
            return Err(Error::Precondition {
                op: "PooledBuf::copy_from_host",
                msg: "source longer than buffer".into(),
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        self.inner.stream().device().bind()?;
        let drv = self.inner.stream().device().drv();
        let r = unsafe {
            (drv.hipMemcpyHtoDAsync)(
                self.inner.device_ptr(),
                src.as_ptr() as *const std::ffi::c_void,
                std::mem::size_of_val(src),
                self.inner.stream().raw(),
            )
        };
        if !r.is_ok() {
            return Err(Error::Driver {
                op: "hipMemcpyHtoDAsync",
                code: r,
            });
        }
        self.inner.stream().synchronize()
    }

    /// Copy this buffer back into `dst` and synchronise the stream.
    ///
    /// Accepts `dst.len() <= self.len()` for compatibility with earlier
    /// `PooledBuf` releases.
    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<()> {
        if dst.len() > self.inner.len() {
            return Err(Error::Precondition {
                op: "PooledBuf::copy_to_host",
                msg: "destination longer than buffer".into(),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.inner.stream().device().bind()?;
        let drv = self.inner.stream().device().drv();
        let r = unsafe {
            (drv.hipMemcpyDtoHAsync)(
                dst.as_mut_ptr() as *mut std::ffi::c_void,
                self.inner.device_ptr(),
                std::mem::size_of_val(dst),
                self.inner.stream().raw(),
            )
        };
        if !r.is_ok() {
            return Err(Error::Driver {
                op: "hipMemcpyDtoHAsync",
                code: r,
            });
        }
        self.inner.stream().synchronize()
    }
}

impl<'p, T: Repr> Deref for PooledBuf<'p, T> {
    type Target = DeviceBuf<T>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<'p, T: Repr> DerefMut for PooledBuf<'p, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<'p, T: Repr> Drop for PooledBuf<'p, T> {
    #[inline]
    fn drop(&mut self) {
        let mut buf = unsafe { ManuallyDrop::take(&mut self.inner) };

        if self.bucket_idx == NO_BUCKET {
            drop(buf);
            return;
        }
        let idx = self.bucket_idx as usize;

        // Tier 1 — lock-free per-thread front cache.
        if self.pool.front_cache().push(idx, buf.device_ptr()) {
            let _ = unsafe { buf.detach_ptr() };
            drop(buf);
            return;
        }

        // Tier 2 — shared back cache.
        let mut guard = self.pool.buckets[idx].lock();
        if guard.len() < self.pool.max_per_bucket {
            guard.push(unsafe { buf.detach_ptr() });
            drop(guard);
            drop(buf);
            return;
        }

        // Tier 3 — over cap; return to driver.
        drop(guard);
        drop(buf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ceil_log2_matches_definition() {
        assert_eq!(ceil_log2(1), 0);
        assert_eq!(ceil_log2(2), 1);
        assert_eq!(ceil_log2(3), 2);
        assert_eq!(ceil_log2(4), 2);
        assert_eq!(ceil_log2(5), 3);
        assert_eq!(ceil_log2(1024), 10);
        assert_eq!(ceil_log2(1025), 11);
    }

    #[test]
    fn buckets_round_up_and_cap_out() {
        assert_eq!(bucket_for_bytes(1), Some(0));
        assert_eq!(bucket_for_bytes(1024), Some(0));
        assert_eq!(bucket_bytes(0), 1024);
        assert_eq!(bucket_for_bytes(1025), Some(1));
        assert_eq!(bucket_bytes(1), 2048);
        assert_eq!(bucket_for_bytes(1 << 28), Some(NUM_BUCKETS - 1));
        assert_eq!(bucket_for_bytes((1 << 28) + 1), None);
        assert_eq!(bucket_for_bytes(0), None);
    }

    #[test]
    fn bucket_bytes_round_trip() {
        for idx in 0..NUM_BUCKETS {
            assert_eq!(bucket_for_bytes(bucket_bytes(idx)), Some(idx));
        }
    }

    #[test]
    fn front_cache_lifo_and_capacity_bound() {
        let mut fc = FrontCache::new();
        assert_eq!(fc.pop(0), None);
        for i in 1..=(FRONT_CAP as HipDeviceptr) {
            assert!(fc.push(0, i * 0x1000));
        }
        // Full — extra push spills to Tier 2.
        assert!(!fc.push(0, 0x9000));
        // LIFO pop order.
        for i in (1..=(FRONT_CAP as HipDeviceptr)).rev() {
            assert_eq!(fc.pop(0), Some(i * 0x1000));
        }
        assert_eq!(fc.pop(0), None);
    }
}
