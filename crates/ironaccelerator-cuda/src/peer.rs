//! Peer access management between CUDA devices — NVLink / PCIe.

use crate::drv::Device;
use iron_cuda_sys::driver::CUdevice_P2PAttribute;
use ironaccelerator_core::Result;
use std::sync::Arc;

/// `true` if `src` can directly read `dst`'s memory.
pub fn can_access(src: &Arc<Device>, dst: &Arc<Device>) -> Result<bool> {
    src.can_access_peer(dst).map_err(Into::into)
}

/// Enable P2P access from `src` to `peer`. Idempotent.
pub fn enable(src: &Arc<Device>, peer: &Arc<Device>) -> Result<()> {
    src.enable_peer_access(peer).map_err(Into::into)
}

/// Enable P2P access in both directions between `a` and `b`.
pub fn enable_bidirectional(a: &Arc<Device>, b: &Arc<Device>) -> Result<()> {
    enable(a, b)?;
    enable(b, a)
}

/// Disable P2P access from `src` to `peer`. Idempotent. Wraps
/// `cuCtxDisablePeerAccess`.
pub fn disable(src: &Arc<Device>, peer: &Arc<Device>) -> Result<()> {
    src.disable_peer_access(peer).map_err(Into::into)
}

/// One P2P link attribute from `src` to `dst`. Wraps `cuDeviceGetP2PAttribute`.
pub fn attribute(src: &Device, dst: &Device, attr: CUdevice_P2PAttribute) -> Result<i32> {
    src.p2p_attribute(dst, attr).map_err(Into::into)
}

/// The directed link `src → dst`, as `cuDeviceGetP2PAttribute` reports it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct P2pLink {
    /// Peer access can be enabled (`ACCESS_SUPPORTED`).
    pub access_supported: bool,
    /// All native atomics work over the link (`NATIVE_ATOMIC_SUPPORTED`).
    pub native_atomics: bool,
    /// Only a subset of native atomics works (`ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED`;
    /// reads `false` on drivers that predate the attribute).
    pub partial_native_atomics: bool,
    /// CUDA arrays are accessible over the link (`CUDA_ARRAY_ACCESS_SUPPORTED`).
    pub cuda_array_access: bool,
    /// Relative link performance; lower is better (`PERFORMANCE_RANK`).
    pub performance_rank: i32,
}

/// Query every attribute of the directed link `src → dst`. `src` and `dst`
/// must be different devices.
pub fn link(src: &Device, dst: &Device) -> Result<P2pLink> {
    use CUdevice_P2PAttribute as A;
    let get = |a| attribute(src, dst, a);
    Ok(P2pLink {
        access_supported: get(A::AccessSupported)? != 0,
        native_atomics: get(A::NativeAtomicSupported)? != 0,
        partial_native_atomics: get(A::OnlyPartialNativeAtomicSupported).unwrap_or(0) != 0,
        cuda_array_access: get(A::CudaArrayAccessSupported)? != 0,
        performance_rank: get(A::PerformanceRank)?,
    })
}

/// `N×N` connectivity matrix.
pub fn topology(devs: &[Arc<Device>]) -> Result<Vec<Vec<bool>>> {
    let n = devs.len();
    let mut m = vec![vec![false; n]; n];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = if i == j {
                true
            } else {
                can_access(&devs[i], &devs[j])?
            };
        }
    }
    Ok(m)
}

/// `N×N` matrix of [`P2pLink`]s; `m[i][j]` describes `devs[i] → devs[j]`.
/// The diagonal is `None`.
pub fn link_topology(devs: &[Arc<Device>]) -> Result<Vec<Vec<Option<P2pLink>>>> {
    let n = devs.len();
    let mut m = vec![vec![None; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                m[i][j] = Some(link(&devs[i], &devs[j])?);
            }
        }
    }
    Ok(m)
}
