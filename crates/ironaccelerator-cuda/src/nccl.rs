//! NCCL safe wrapper.
//!
//! Single-process multi-GPU groups use [`CommGroup::from_devices`], which
//! performs the classic `ncclGroupStart` / per-rank `ncclCommInitRank` /
//! `ncclGroupEnd` dance. Multi-process init goes through
//! [`CommGroup::from_rank`] with a shared [`Id`].
//!
//! # Peer-to-peer transport
//!
//! NCCL picks its intra-node transport itself. By default it uses P2P only
//! for GPU pairs under a common PCIe switch; pairs whose path crosses the CPU
//! (`nvidia-smi topo -m` level `NODE` or `SYS`) silently fall back to shared
//! memory unless the process runs with `NCCL_P2P_LEVEL=SYS`. NCCL also keeps
//! persistent peer mappings, which need a BAR1 aperture that covers the
//! framebuffer: with a 256 MiB BAR1 the first collective can hang even though
//! `cuMemcpyPeer` works. [`crate::peer::readiness`] reports both conditions
//! (and P2P blocked by the driver, and a translated-mode IOMMU) before you
//! build a [`CommGroup`]. This module never sets `NCCL_*` variables.

use crate::drv::{Device, DeviceBuf, Repr};
use iron_cuda_sys::nccl as sys;
use ironaccelerator_core::{Error, Result};
use std::any::TypeId;
use std::ffi::c_int;
use std::sync::Arc;

pub use sys::NcclUniqueId as Id;

fn fns() -> Result<&'static sys::NcclFns> {
    sys::fns().map_err(|e| {
        Error::Other(Box::leak(
            format!("nccl not available: {e}").into_boxed_str(),
        ))
    })
}

fn check(_op: &'static str, s: sys::NcclResult) -> Result<()> {
    if s.is_ok() {
        Ok(())
    } else {
        Err(Error::Backend {
            backend: ironaccelerator_core::BackendKind::Cuda,
            code: s.raw() as i64,
        })
    }
}

fn dtype_of<T: Repr>() -> Result<sys::NcclDataType> {
    let t = TypeId::of::<T>();
    Ok(if t == TypeId::of::<i8>() {
        sys::NcclDataType::Int8
    } else if t == TypeId::of::<u8>() {
        sys::NcclDataType::Uint8
    } else if t == TypeId::of::<i32>() {
        sys::NcclDataType::Int32
    } else if t == TypeId::of::<u32>() {
        sys::NcclDataType::Uint32
    } else if t == TypeId::of::<i64>() {
        sys::NcclDataType::Int64
    } else if t == TypeId::of::<u64>() {
        sys::NcclDataType::Uint64
    } else if t == TypeId::of::<f32>() {
        sys::NcclDataType::Float32
    } else if t == TypeId::of::<f64>() {
        sys::NcclDataType::Float64
    } else {
        return Err(Error::Other(
            "nccl: unsupported element type (use i8/u8/i32/u32/i64/u64/f32/f64)",
        ));
    })
}

/// Reduction operator for NCCL collectives, mirroring `ncclRedOp_t`.
#[derive(Copy, Clone, Debug)]
pub enum ReduceOp {
    /// Mirrors `ncclSum`.
    Sum,
    /// Mirrors `ncclProd`.
    Prod,
    /// Mirrors `ncclMax`.
    Max,
    /// Mirrors `ncclMin`.
    Min,
    /// Mirrors `ncclAvg`.
    Avg,
}

impl ReduceOp {
    fn to_sys(self) -> sys::NcclRedOp {
        match self {
            ReduceOp::Sum => sys::NcclRedOp::Sum,
            ReduceOp::Prod => sys::NcclRedOp::Prod,
            ReduceOp::Max => sys::NcclRedOp::Max,
            ReduceOp::Min => sys::NcclRedOp::Min,
            ReduceOp::Avg => sys::NcclRedOp::Avg,
        }
    }
}

/// One rank's communicator handle plus the device it's bound to.
pub struct RankComm {
    comm: sys::NcclComm,
    device: Arc<Device>,
}

unsafe impl Send for RankComm {}
unsafe impl Sync for RankComm {}

impl Drop for RankComm {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.ncclCommDestroy)(self.comm);
            }
        }
    }
}

/// Per-rank NCCL communicators owned by this process.
pub struct CommGroup {
    comms: Vec<RankComm>,
}

impl CommGroup {
    /// Generate a fresh NCCL unique ID (one per training job).
    pub fn new_id() -> Result<Id> {
        let f = fns()?;
        let mut id = Id::default();
        unsafe {
            check("ncclGetUniqueId", (f.ncclGetUniqueId)(&mut id))?;
        }
        Ok(id)
    }

    /// Single-process multi-GPU init. Creates one communicator per device,
    /// numbered in argument order.
    pub fn from_devices(devices: &[Arc<Device>]) -> Result<Self> {
        let f = fns()?;
        let n = devices.len() as c_int;
        if n == 0 {
            return Err(Error::Other("nccl::from_devices: empty device list"));
        }
        let id = Self::new_id()?;
        let mut comms: Vec<RankComm> = Vec::with_capacity(devices.len());
        unsafe {
            check("ncclGroupStart", (f.ncclGroupStart)())?;
        }
        for (rank, dev) in devices.iter().enumerate() {
            dev.bind()?;
            let mut c = sys::NcclComm::default();
            unsafe {
                check(
                    "ncclCommInitRank",
                    (f.ncclCommInitRank)(&mut c, n, id, rank as c_int),
                )?;
            }
            comms.push(RankComm {
                comm: c,
                device: dev.clone(),
            });
        }
        unsafe {
            check("ncclGroupEnd", (f.ncclGroupEnd)())?;
        }
        Ok(Self { comms })
    }

    /// Multi-process init: one rank per process, using a shared `id`.
    pub fn from_rank(device: &Arc<Device>, rank: usize, world_size: usize, id: Id) -> Result<Self> {
        let f = fns()?;
        device.bind()?;
        let mut c = sys::NcclComm::default();
        unsafe {
            check(
                "ncclCommInitRank",
                (f.ncclCommInitRank)(&mut c, world_size as c_int, id, rank as c_int),
            )?;
        }
        Ok(Self {
            comms: vec![RankComm {
                comm: c,
                device: device.clone(),
            }],
        })
    }

    /// Number of ranks held by this group.
    #[inline]
    pub fn ranks(&self) -> usize {
        self.comms.len()
    }

    fn pick(&self, rank: usize) -> Result<&RankComm> {
        self.comms
            .get(rank)
            .ok_or(Error::Other("nccl: rank out of range"))
    }

    /// Out-of-place all-reduce of `send` into `recv` on `rank`'s device (`ncclAllReduce`).
    pub fn all_reduce<T: Repr>(
        &self,
        rank: usize,
        send: &DeviceBuf<T>,
        recv: &mut DeviceBuf<T>,
        op: ReduceOp,
        stream: &crate::drv::Stream,
    ) -> Result<()> {
        let f = fns()?;
        let rc = self.pick(rank)?;
        rc.device.bind()?;
        unsafe {
            check(
                "ncclAllReduce",
                (f.ncclAllReduce)(
                    send.device_ptr() as *const _,
                    recv.device_ptr() as *mut _,
                    send.len(),
                    dtype_of::<T>()?,
                    op.to_sys(),
                    rc.comm,
                    stream.raw(),
                ),
            )
        }
    }

    /// In-place all-reduce on `buf` for `rank` (`ncclAllReduce` with identical send and recv buffers).
    pub fn all_reduce_in_place<T: Repr>(
        &self,
        rank: usize,
        buf: &mut DeviceBuf<T>,
        op: ReduceOp,
        stream: &crate::drv::Stream,
    ) -> Result<()> {
        let f = fns()?;
        let rc = self.pick(rank)?;
        rc.device.bind()?;
        unsafe {
            check(
                "ncclAllReduce",
                (f.ncclAllReduce)(
                    buf.device_ptr() as *const _,
                    buf.device_ptr() as *mut _,
                    buf.len(),
                    dtype_of::<T>()?,
                    op.to_sys(),
                    rc.comm,
                    stream.raw(),
                ),
            )
        }
    }

    /// All-gather: each rank's `send` is concatenated into `recv` (`ncclAllGather`).
    pub fn all_gather<T: Repr>(
        &self,
        rank: usize,
        send: &DeviceBuf<T>,
        recv: &mut DeviceBuf<T>,
        stream: &crate::drv::Stream,
    ) -> Result<()> {
        let f = fns()?;
        let rc = self.pick(rank)?;
        rc.device.bind()?;
        unsafe {
            check(
                "ncclAllGather",
                (f.ncclAllGather)(
                    send.device_ptr() as *const _,
                    recv.device_ptr() as *mut _,
                    send.len(),
                    dtype_of::<T>()?,
                    rc.comm,
                    stream.raw(),
                ),
            )
        }
    }

    /// Broadcasts `send` from rank `root` into `recv` on every rank (`ncclBroadcast`).
    pub fn broadcast<T: Repr>(
        &self,
        rank: usize,
        root: i32,
        send: &DeviceBuf<T>,
        recv: &mut DeviceBuf<T>,
        stream: &crate::drv::Stream,
    ) -> Result<()> {
        let f = fns()?;
        let rc = self.pick(rank)?;
        rc.device.bind()?;
        unsafe {
            check(
                "ncclBroadcast",
                (f.ncclBroadcast)(
                    send.device_ptr() as *const _,
                    recv.device_ptr() as *mut _,
                    send.len(),
                    dtype_of::<T>()?,
                    root,
                    rc.comm,
                    stream.raw(),
                ),
            )
        }
    }

    /// Reduce-scatter: reduces `send` across ranks and leaves each rank its `recv`-sized chunk (`ncclReduceScatter`).
    pub fn reduce_scatter<T: Repr>(
        &self,
        rank: usize,
        send: &DeviceBuf<T>,
        recv: &mut DeviceBuf<T>,
        op: ReduceOp,
        stream: &crate::drv::Stream,
    ) -> Result<()> {
        let f = fns()?;
        let rc = self.pick(rank)?;
        rc.device.bind()?;
        unsafe {
            check(
                "ncclReduceScatter",
                (f.ncclReduceScatter)(
                    send.device_ptr() as *const _,
                    recv.device_ptr() as *mut _,
                    recv.len(),
                    dtype_of::<T>()?,
                    op.to_sys(),
                    rc.comm,
                    stream.raw(),
                ),
            )
        }
    }

    /// Wrap a closure in `ncclGroupStart`/`ncclGroupEnd` — required when
    /// issuing multiple collectives across ranks from a single thread.
    pub fn group<F: FnOnce() -> Result<()>>(f: F) -> Result<()> {
        let n = fns()?;
        unsafe {
            check("ncclGroupStart", (n.ncclGroupStart)())?;
        }
        let r = f();
        unsafe {
            check("ncclGroupEnd", (n.ncclGroupEnd)())?;
        }
        r
    }
}

/// Opens every visible CUDA device and builds a single-process communicator group over all of them.
pub fn world_from_all_devices() -> Result<(Vec<Arc<Device>>, CommGroup)> {
    let n = Device::count()?;
    let devices: Vec<Arc<Device>> = (0..n)
        .map(Device::open)
        .collect::<crate::drv::Result<Vec<_>>>()
        .map_err(|e| Error::Backend {
            backend: ironaccelerator_core::BackendKind::Cuda,
            code: e.numeric(),
        })?;
    let group = CommGroup::from_devices(&devices)?;
    Ok((devices, group))
}
