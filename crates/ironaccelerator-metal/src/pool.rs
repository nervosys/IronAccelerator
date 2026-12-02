//! Size-class recycling buffer pool for Metal (`MTLHeap`-backed on Apple targets).
//!
//! On Apple targets (`target_vendor = "apple"`), `MemPool` pre-allocates an
//! `MTLHeap` in shared storage mode and recycles power-of-two `MTLBuffer`
//! allocations (1 KiB..256 MiB) across dispatch loops, falling back to
//! standalone device allocations when the heap is exhausted or a request
//! exceeds 256 MiB.

/// Smallest power-of-two byte size we bucket (1 KiB).
pub const MIN_BUCKET_LOG2: u32 = 10;
/// Largest power-of-two byte size we bucket (256 MiB).
pub const MAX_BUCKET_LOG2: u32 = 28;
/// Number of power-of-two buckets.
pub const NUM_BUCKETS: usize = (MAX_BUCKET_LOG2 - MIN_BUCKET_LOG2 + 1) as usize;

/// Bucket index for `bytes`, or `None` for 0 or requests exceeding 256 MiB.
#[inline]
pub const fn bucket_for_bytes(bytes: usize) -> Option<usize> {
    if bytes == 0 {
        return None;
    }
    let log2 = usize::BITS - bytes.saturating_sub(1).leading_zeros();
    let clamped = if log2 < MIN_BUCKET_LOG2 {
        MIN_BUCKET_LOG2
    } else {
        log2
    };
    if clamped > MAX_BUCKET_LOG2 {
        None
    } else {
        Some((clamped - MIN_BUCKET_LOG2) as usize)
    }
}

/// Byte capacity of `bucket`.
#[inline]
pub const fn bucket_bytes(bucket: usize) -> usize {
    1usize << (bucket as u32 + MIN_BUCKET_LOG2)
}

#[cfg(target_vendor = "apple")]
mod apple {
    use super::*;
    use crate::drv::{Buffer, Device};
    use ironaccelerator_core::{Error, Result};
    use metal::{Heap, HeapDescriptor, MTLHeapType, MTLResourceOptions, MTLStorageMode};
    use std::sync::{Arc, Mutex};

    const DEFAULT_MAX_PER_BUCKET: usize = 32;
    const DEFAULT_HEAP_BYTES: u64 = 64 * 1024 * 1024;

    /// `MTLHeap`-backed recycling buffer pool for Apple Metal devices.
    pub struct MemPool {
        device: Arc<Device>,
        heap: Option<Heap>,
        buckets: [Mutex<Vec<Arc<Buffer>>>; NUM_BUCKETS],
        max_per_bucket: usize,
        shared: bool,
    }

    unsafe impl Send for MemPool {}
    unsafe impl Sync for MemPool {}

    impl MemPool {
        /// Create a shared-storage pool backed by a 64 MiB `MTLHeap` (falling
        /// back to standalone buffers if the heap cannot satisfy an allocation).
        pub fn new(device: Arc<Device>) -> Self {
            Self::with_options(device, DEFAULT_HEAP_BYTES, DEFAULT_MAX_PER_BUCKET, true)
        }

        /// Create a pool with explicit heap size, per-bucket cap, and storage mode.
        pub fn with_options(
            device: Arc<Device>,
            heap_bytes: u64,
            max_per_bucket: usize,
            shared: bool,
        ) -> Self {
            let heap = if heap_bytes > 0 {
                let desc = HeapDescriptor::new();
                desc.set_heap_type(MTLHeapType::Automatic);
                desc.set_size(heap_bytes);
                desc.set_storage_mode(if shared {
                    MTLStorageMode::Shared
                } else {
                    MTLStorageMode::Private
                });
                Some(device.raw().new_heap(&desc))
            } else {
                None
            };
            Self {
                device,
                heap,
                buckets: core::array::from_fn(|_| Mutex::new(Vec::new())),
                max_per_bucket,
                shared,
            }
        }

        /// Allocate a buffer of at least `bytes` bytes, recycling from the pool
        /// or sub-allocating from the `MTLHeap` when possible.
        pub fn alloc(&self, bytes: usize) -> Result<PooledBuffer<'_>> {
            if bytes == 0 {
                return Err(Error::InvalidArgument("MemPool::alloc: size is zero"));
            }
            if let Some(idx) = bucket_for_bytes(bytes) {
                if let Some(buf) = self.buckets[idx]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pop()
                {
                    return Ok(PooledBuffer {
                        buf: Some(buf),
                        pool: self,
                        bucket: Some(idx),
                        requested_bytes: bytes,
                    });
                }
                let cap = bucket_bytes(idx);
                let buf = self.alloc_fresh(cap)?;
                return Ok(PooledBuffer {
                    buf: Some(buf),
                    pool: self,
                    bucket: Some(idx),
                    requested_bytes: bytes,
                });
            }
            let buf = self.device.new_buffer(bytes, self.shared)?;
            Ok(PooledBuffer {
                buf: Some(buf),
                pool: self,
                bucket: None,
                requested_bytes: bytes,
            })
        }

        fn alloc_fresh(&self, bytes: usize) -> Result<Arc<Buffer>> {
            let opts = if self.shared {
                MTLResourceOptions::StorageModeShared
            } else {
                MTLResourceOptions::StorageModePrivate
            };
            if let Some(heap) = &self.heap {
                if let Some(mtl_buf) = heap.new_buffer(bytes as u64, opts) {
                    return Ok(Buffer::from_raw_parts(self.device.clone(), mtl_buf, bytes));
                }
            }
            self.device.new_buffer(bytes, self.shared)
        }

        /// Release every cached buffer back to Metal / the backing `MTLHeap`.
        pub fn shrink(&self) {
            for b in &self.buckets {
                b.lock().unwrap_or_else(|e| e.into_inner()).clear();
            }
        }
    }

    /// A pooled Metal [`Buffer`] that returns to its [`MemPool`] on drop.
    pub struct PooledBuffer<'p> {
        buf: Option<Arc<Buffer>>,
        pool: &'p MemPool,
        bucket: Option<usize>,
        requested_bytes: usize,
    }

    impl<'p> PooledBuffer<'p> {
        /// Requested logical byte length.
        #[inline]
        pub fn requested_bytes(&self) -> usize {
            self.requested_bytes
        }

        /// Detach the inner `Arc<Buffer>` so it does not return to the pool.
        pub fn into_inner(mut self) -> Arc<Buffer> {
            self.buf.take().expect("PooledBuffer already taken")
        }
    }

    impl<'p> core::ops::Deref for PooledBuffer<'p> {
        type Target = Arc<Buffer>;
        #[inline]
        fn deref(&self) -> &Self::Target {
            self.buf.as_ref().expect("PooledBuffer live")
        }
    }

    impl<'p> Drop for PooledBuffer<'p> {
        fn drop(&mut self) {
            if let Some(buf) = self.buf.take() {
                if let Some(idx) = self.bucket {
                    let mut g = self.pool.buckets[idx]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if g.len() < self.pool.max_per_bucket {
                        g.push(buf);
                    }
                }
            }
        }
    }
}

#[cfg(target_vendor = "apple")]
pub use apple::{MemPool, PooledBuffer};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_indexing_round_trips() {
        assert_eq!(bucket_for_bytes(0), None);
        assert_eq!(bucket_for_bytes(1), Some(0));
        assert_eq!(bucket_for_bytes(1024), Some(0));
        assert_eq!(bucket_for_bytes(1025), Some(1));
        assert_eq!(bucket_for_bytes(1 << 28), Some(NUM_BUCKETS - 1));
        assert_eq!(bucket_for_bytes((1 << 28) + 1), None);
        for idx in 0..NUM_BUCKETS {
            assert_eq!(bucket_for_bytes(bucket_bytes(idx)), Some(idx));
        }
    }
}
