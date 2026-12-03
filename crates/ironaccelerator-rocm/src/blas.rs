//! hipBLASLt safe wrapper — mirrors `ironaccelerator_cuda::blas`.
//!
//! Narrow surface: handle, descriptor, layout, preference, heuristic, matmul.
//! Higher-level GEMM recipes compose these primitives.

use crate::drv::{self, DeviceBuf, Stream};
use iron_rocm_sys::hip::HipDeviceptr;
use iron_rocm_sys::hipblas as blas_sys;
use iron_rocm_sys::hipblaslt as sys;
use ironaccelerator_core::{BackendKind, Error, Result};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

pub use blas_sys::HIPBLAS_GEMM_DEFAULT;
pub use sys::{
    HipblasComputeType as ComputeType, HipblasDataType as DType, HipblasLtEpilogue as Epilogue,
    HipblasLtOrder as Order, HipblasOp as Op, HipblasPointerMode as PointerMode,
};

fn fns() -> Result<&'static sys::HipblasLtFns> {
    sys::fns().map_err(|e| {
        Error::Other(Box::leak(
            format!("hipblasLt not available: {e}").into_boxed_str(),
        ))
    })
}

fn blas_fns() -> Result<&'static blas_sys::HipblasFns> {
    blas_sys::fns().map_err(|e| {
        Error::Other(Box::leak(
            format!("hipblas not available: {e}").into_boxed_str(),
        ))
    })
}

fn check(_op: &'static str, s: sys::HipblasStatus) -> Result<()> {
    if s.is_ok() {
        Ok(())
    } else {
        Err(Error::Backend {
            backend: BackendKind::Rocm,
            code: s.raw() as i64,
        })
    }
}

// ─── Handle ─────────────────────────────────────────────────────────────────

/// Owned hipBLASLt handle (`hipblasLtCreate`), bound to a device.
pub struct BlasLt {
    handle: sys::HipblasLtHandle,
    _device: Arc<drv::Device>,
}

unsafe impl Send for BlasLt {}
unsafe impl Sync for BlasLt {}

impl BlasLt {
    /// Creates a hipBLASLt handle on `device` via `hipblasLtCreate`.
    pub fn new(device: Arc<drv::Device>) -> Result<Arc<Self>> {
        device.bind()?;
        let f = fns()?;
        let mut h = sys::HipblasLtHandle::default();
        unsafe {
            check("hipblasLtCreate", (f.hipblasLtCreate)(&mut h))?;
        }
        Ok(Arc::new(Self {
            handle: h,
            _device: device,
        }))
    }

    #[inline]
    /// Returns the raw `hipblasLtHandle_t`.
    pub fn raw(&self) -> sys::HipblasLtHandle {
        self.handle
    }
}

impl Drop for BlasLt {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.hipblasLtDestroy)(self.handle);
            }
        }
    }
}

// ─── Process-wide handle cache, keyed by device ordinal ─────────────────────

static HANDLES: once_cell::sync::Lazy<Mutex<HashMap<u32, Arc<BlasLt>>>> =
    once_cell::sync::Lazy::new(|| Mutex::new(HashMap::new()));

/// Returns the process-wide hipBLASLt handle for the stream's device, creating
/// it on first use. Uses double-checked insertion so concurrent misses converge
/// on a single shared `Arc<BlasLt>`.
pub fn handle_for(stream: &Arc<Stream>) -> Result<Arc<BlasLt>> {
    let device = stream.device();
    let ord = device.ordinal();
    {
        let g = HANDLES.lock();
        if let Some(h) = g.get(&ord) {
            return Ok(h.clone());
        }
    }
    let created = BlasLt::new(device.clone())?;
    let mut g = HANDLES.lock();
    Ok(g.entry(ord).or_insert(created).clone())
}

// ─── Classic hipBLAS handle ────────────────────────────────────────────────

/// Owned classic hipBLAS handle (`hipblasCreate`), bound to a device.
pub struct Blas {
    handle: blas_sys::HipblasHandle,
    _device: Arc<drv::Device>,
}

unsafe impl Send for Blas {}
unsafe impl Sync for Blas {}

impl Blas {
    /// Creates a hipBLAS handle on `device` via `hipblasCreate`.
    pub fn new(device: Arc<drv::Device>) -> Result<Arc<Self>> {
        device.bind()?;
        let f = blas_fns()?;
        let mut h = blas_sys::HipblasHandle::default();
        unsafe {
            check("hipblasCreate", (f.hipblasCreate)(&mut h))?;
        }
        Ok(Arc::new(Self {
            handle: h,
            _device: device,
        }))
    }

    /// Rebinds this handle to `stream` via `hipblasSetStream`.
    pub fn set_stream(&self, stream: &Stream) -> Result<()> {
        let f = blas_fns()?;
        unsafe {
            check(
                "hipblasSetStream",
                (f.hipblasSetStream)(self.handle, stream.raw()),
            )
        }
    }

    /// Queries the hipBLAS library version via `hipblasGetVersion`, as
    /// `major * 10000 + minor * 100 + patch`.
    ///
    /// Returns [`Error::Unsupported`] on hipBLAS 3.2 (ROCm 7.2) and earlier,
    /// which do not export `hipblasGetVersion`.
    pub fn version(&self) -> Result<i32> {
        let f = blas_fns()?;
        let get = f.hipblasGetVersion.ok_or(Error::Unsupported(
            "hipblasGetVersion: not exported by this hipBLAS (added after 3.2)",
        ))?;
        let mut v = 0;
        unsafe {
            check("hipblasGetVersion", get(self.handle, &mut v))?;
        }
        Ok(v)
    }

    /// Raw `hipblasHandle_t`.
    #[inline]
    pub fn raw(&self) -> blas_sys::HipblasHandle {
        self.handle
    }

    /// Single-precision GEMM `C = alpha * op(A) * op(B) + beta * C` via `hipblasSgemm`.
    ///
    /// # Safety
    /// Device pointers and leading dimensions must be valid for the given `(m, n, k)` matrix shapes.
    pub unsafe fn sgemm(
        &self,
        trans_a: Op,
        trans_b: Op,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: HipDeviceptr,
        lda: i32,
        b: HipDeviceptr,
        ldb: i32,
        beta: f32,
        c: HipDeviceptr,
        ldc: i32,
    ) -> Result<()> {
        let f = blas_fns()?;
        check(
            "hipblasSgemm",
            (f.hipblasSgemm)(
                self.handle,
                trans_a,
                trans_b,
                m,
                n,
                k,
                &alpha,
                a as *const f32,
                lda,
                b as *const f32,
                ldb,
                &beta,
                c as *mut f32,
                ldc,
            ),
        )
    }

    /// Double-precision GEMM `C = alpha * op(A) * op(B) + beta * C` via `hipblasDgemm`.
    ///
    /// # Safety
    /// Device pointers and leading dimensions must be valid for the given `(m, n, k)` matrix shapes.
    pub unsafe fn dgemm(
        &self,
        trans_a: Op,
        trans_b: Op,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: HipDeviceptr,
        lda: i32,
        b: HipDeviceptr,
        ldb: i32,
        beta: f64,
        c: HipDeviceptr,
        ldc: i32,
    ) -> Result<()> {
        let f = blas_fns()?;
        check(
            "hipblasDgemm",
            (f.hipblasDgemm)(
                self.handle,
                trans_a,
                trans_b,
                m,
                n,
                k,
                &alpha,
                a as *const f64,
                lda,
                b as *const f64,
                ldb,
                &beta,
                c as *mut f64,
                ldc,
            ),
        )
    }

    /// Mixed-precision GEMM via `hipblasGemmEx`. `alpha` and `beta` are host
    /// scalars of the compute type's width (`f32` for `ComputeType::F32`);
    /// pass [`HIPBLAS_GEMM_DEFAULT`] as `algo`.
    ///
    /// # Safety
    /// All operand pointers, dtypes, and host scalar slices (`alpha`, `beta`)
    /// must agree with `compute_type` and the matrix dimensions.
    pub unsafe fn gemm_ex(
        &self,
        trans_a: Op,
        trans_b: Op,
        m: i32,
        n: i32,
        k: i32,
        alpha: &[u8],
        a: HipDeviceptr,
        a_type: DType,
        lda: i32,
        b: HipDeviceptr,
        b_type: DType,
        ldb: i32,
        beta: &[u8],
        c: HipDeviceptr,
        c_type: DType,
        ldc: i32,
        compute_type: ComputeType,
        algo: u32,
    ) -> Result<()> {
        let f = blas_fns()?;
        check(
            "hipblasGemmEx",
            (f.hipblasGemmEx)(
                self.handle,
                trans_a,
                trans_b,
                m,
                n,
                k,
                alpha.as_ptr() as *const c_void,
                a as *const c_void,
                a_type,
                lda,
                b as *const c_void,
                b_type,
                ldb,
                beta.as_ptr() as *const c_void,
                c as *mut c_void,
                c_type,
                ldc,
                compute_type,
                algo,
            ),
        )
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        if let Ok(f) = blas_fns() {
            unsafe {
                let _ = (f.hipblasDestroy)(self.handle);
            }
        }
    }
}

static BLAS_HANDLES: once_cell::sync::Lazy<Mutex<HashMap<u32, Arc<Blas>>>> =
    once_cell::sync::Lazy::new(|| Mutex::new(HashMap::new()));

/// Returns the process-wide classic hipBLAS handle for `stream`'s device,
/// binding it to `stream` before returning. Race-free under concurrent misses.
pub fn blas_handle_for(stream: &Arc<Stream>) -> Result<Arc<Blas>> {
    let device = stream.device();
    let ord = device.ordinal();
    let handle = {
        let g = BLAS_HANDLES.lock();
        g.get(&ord).cloned()
    };
    let handle = match handle {
        Some(h) => h,
        None => {
            let created = Blas::new(device.clone())?;
            let mut g = BLAS_HANDLES.lock();
            g.entry(ord).or_insert(created).clone()
        }
    };
    handle.set_stream(stream)?;
    Ok(handle)
}

// ─── Matmul descriptor ──────────────────────────────────────────────────────

/// Wraps `hipblasLtMatmulDesc_t`, holding the compute and scale types.
pub struct MatmulDesc {
    raw: sys::HipblasLtMatmulDesc,
}
unsafe impl Send for MatmulDesc {}
unsafe impl Sync for MatmulDesc {}

impl MatmulDesc {
    /// Creates a matmul descriptor via `hipblasLtMatmulDescCreate`.
    pub fn new(compute: ComputeType, scale: DType) -> Result<Self> {
        let f = fns()?;
        let mut raw = sys::HipblasLtMatmulDesc::default();
        unsafe {
            check(
                "hipblasLtMatmulDescCreate",
                (f.hipblasLtMatmulDescCreate)(&mut raw, compute, scale),
            )?;
        }
        Ok(Self { raw })
    }

    /// Sets the A and B transpose ops via `hipblasLtMatmulDescSetAttribute`.
    pub fn set_transpose(&mut self, trans_a: Op, trans_b: Op) -> Result<()> {
        let f = fns()?;
        let ta = trans_a as u32;
        let tb = trans_b as u32;
        unsafe {
            check(
                "hipblasLtMatmulDescSetAttribute(TransA)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulDescAttr::TransA,
                    &ta as *const u32 as *const c_void,
                    std::mem::size_of::<u32>(),
                ),
            )?;
            check(
                "hipblasLtMatmulDescSetAttribute(TransB)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulDescAttr::TransB,
                    &tb as *const u32 as *const c_void,
                    std::mem::size_of::<u32>(),
                ),
            )?;
        }
        Ok(())
    }

    /// Sets the epilogue via `hipblasLtMatmulDescSetAttribute`.
    pub fn set_epilogue(&mut self, epi: Epilogue) -> Result<()> {
        let f = fns()?;
        let v = epi as u32;
        unsafe {
            check(
                "hipblasLtMatmulDescSetAttribute(Epilogue)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulDescAttr::Epilogue,
                    &v as *const u32 as *const c_void,
                    std::mem::size_of::<u32>(),
                ),
            )
        }
    }

    /// Sets the bias vector device pointer via `hipblasLtMatmulDescSetAttribute`.
    pub fn set_bias_pointer(&mut self, ptr: HipDeviceptr) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "hipblasLtMatmulDescSetAttribute(BiasPointer)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulDescAttr::BiasPointer,
                    &ptr as *const _ as *const c_void,
                    std::mem::size_of::<u64>(),
                ),
            )
        }
    }

    /// Sets the device pointer for the scale tensor selected by `which`.
    pub fn set_scale_pointer(&mut self, which: ScaleTensor, ptr: HipDeviceptr) -> Result<()> {
        let f = fns()?;
        let attr = match which {
            ScaleTensor::A => sys::HipblasLtMatmulDescAttr::ScaleA,
            ScaleTensor::B => sys::HipblasLtMatmulDescAttr::ScaleB,
            ScaleTensor::C => sys::HipblasLtMatmulDescAttr::ScaleC,
            ScaleTensor::D => sys::HipblasLtMatmulDescAttr::ScaleD,
        };
        unsafe {
            check(
                "hipblasLtMatmulDescSetAttribute(Scale)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    attr,
                    &ptr as *const _ as *const c_void,
                    std::mem::size_of::<u64>(),
                ),
            )
        }
    }

    /// Sets the data type of the bias vector via `hipblasLtMatmulDescSetAttribute`.
    pub fn set_bias_data_type(&mut self, dtype: DType) -> Result<()> {
        let f = fns()?;
        let v = dtype as u32;
        unsafe {
            check(
                "hipblasLtMatmulDescSetAttribute(BiasDataType)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulDescAttr::BiasDataType,
                    &v as *const u32 as *const c_void,
                    std::mem::size_of::<u32>(),
                ),
            )
        }
    }

    /// Sets the epilogue auxiliary output buffer pointer.
    pub fn set_epilogue_aux_pointer(&mut self, ptr: HipDeviceptr) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "hipblasLtMatmulDescSetAttribute(EpilogueAuxPointer)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulDescAttr::EpilogueAuxPointer,
                    &ptr as *const _ as *const c_void,
                    std::mem::size_of::<u64>(),
                ),
            )
        }
    }

    /// Sets the epilogue auxiliary scale pointer (for FP8 aux outputs).
    pub fn set_epilogue_aux_scale_pointer(&mut self, ptr: HipDeviceptr) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "hipblasLtMatmulDescSetAttribute(EpilogueAuxScalePointer)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulDescAttr::EpilogueAuxScalePointer,
                    &ptr as *const _ as *const c_void,
                    std::mem::size_of::<u64>(),
                ),
            )
        }
    }

    /// Sets the leading dimension of the epilogue auxiliary buffer.
    pub fn set_epilogue_aux_ld(&mut self, ld: i64) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "hipblasLtMatmulDescSetAttribute(EpilogueAuxLd)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulDescAttr::EpilogueAuxLd,
                    &ld as *const _ as *const c_void,
                    std::mem::size_of::<i64>(),
                ),
            )
        }
    }

    /// Sets the batch stride of the epilogue auxiliary buffer.
    pub fn set_epilogue_aux_batch_stride(&mut self, stride: i64) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "hipblasLtMatmulDescSetAttribute(EpilogueAuxBatchStride)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulDescAttr::EpilogueAuxBatchStride,
                    &stride as *const _ as *const c_void,
                    std::mem::size_of::<i64>(),
                ),
            )
        }
    }

    /// Sets the device pointer where hipBLASLt writes `amax(|D|)` (FP8 dynamic scaling).
    pub fn set_amax_d_pointer(&mut self, ptr: HipDeviceptr) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "hipblasLtMatmulDescSetAttribute(AmaxD)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulDescAttr::AmaxD,
                    &ptr as *const _ as *const c_void,
                    std::mem::size_of::<u64>(),
                ),
            )
        }
    }

    /// Sets whether alpha/beta scalars live on host or device.
    pub fn set_pointer_mode(&mut self, mode: PointerMode) -> Result<()> {
        let f = fns()?;
        let v = mode as u32;
        unsafe {
            check(
                "hipblasLtMatmulDescSetAttribute(PointerMode)",
                (f.hipblasLtMatmulDescSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulDescAttr::PointerMode,
                    &v as *const u32 as *const c_void,
                    std::mem::size_of::<u32>(),
                ),
            )
        }
    }

    #[inline]
    /// Returns the raw `hipblasLtMatmulDesc_t`.
    pub fn raw(&self) -> sys::HipblasLtMatmulDesc {
        self.raw
    }
}

impl Drop for MatmulDesc {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.hipblasLtMatmulDescDestroy)(self.raw);
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
/// Matmul operand that a scale pointer applies to.
pub enum ScaleTensor {
    /// Scale for operand A.
    A,
    /// Scale for operand B.
    B,
    /// Scale for operand C.
    C,
    /// Scale for operand D.
    D,
}

// ─── Matrix layout ──────────────────────────────────────────────────────────

/// Wraps `hipblasLtMatrixLayout_t`, describing one matrix operand.
pub struct MatrixLayout {
    raw: sys::HipblasLtMatrixLayout,
}
unsafe impl Send for MatrixLayout {}
unsafe impl Sync for MatrixLayout {}

impl MatrixLayout {
    /// Creates a layout via `hipblasLtMatrixLayoutCreate` for a `rows` x `cols` matrix with leading dimension `ld`.
    pub fn new(dtype: DType, rows: u64, cols: u64, ld: i64) -> Result<Self> {
        let f = fns()?;
        let mut raw = sys::HipblasLtMatrixLayout::default();
        unsafe {
            check(
                "hipblasLtMatrixLayoutCreate",
                (f.hipblasLtMatrixLayoutCreate)(&mut raw, dtype, rows, cols, ld),
            )?;
        }
        Ok(Self { raw })
    }

    /// Sets the strided-batch count and batch stride (in elements) via `hipblasLtMatrixLayoutSetAttribute`.
    pub fn set_batch(&mut self, count: i32, stride: i64) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "hipblasLtMatrixLayoutSetAttribute(BatchCount)",
                (f.hipblasLtMatrixLayoutSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatrixLayoutAttr::BatchCount,
                    &count as *const _ as *const c_void,
                    std::mem::size_of::<i32>(),
                ),
            )?;
            check(
                "hipblasLtMatrixLayoutSetAttribute(StridedBatchOffset)",
                (f.hipblasLtMatrixLayoutSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatrixLayoutAttr::StridedBatchOffset,
                    &stride as *const _ as *const c_void,
                    std::mem::size_of::<i64>(),
                ),
            )?;
        }
        Ok(())
    }

    /// Sets the matrix storage order (column-major or row-major).
    pub fn set_order(&mut self, order: Order) -> Result<()> {
        let f = fns()?;
        let v = order as u32;
        unsafe {
            check(
                "hipblasLtMatrixLayoutSetAttribute(Order)",
                (f.hipblasLtMatrixLayoutSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatrixLayoutAttr::Order,
                    &v as *const u32 as *const c_void,
                    std::mem::size_of::<u32>(),
                ),
            )
        }
    }

    #[inline]
    /// Returns the raw `hipblasLtMatrixLayout_t`.
    pub fn raw(&self) -> sys::HipblasLtMatrixLayout {
        self.raw
    }
}

impl Drop for MatrixLayout {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.hipblasLtMatrixLayoutDestroy)(self.raw);
            }
        }
    }
}

// ─── Preference ─────────────────────────────────────────────────────────────

/// Wraps `hipblasLtMatmulPreference_t`, holding algorithm-search constraints.
pub struct Preference {
    raw: sys::HipblasLtMatmulPreference,
}
unsafe impl Send for Preference {}
unsafe impl Sync for Preference {}

impl Preference {
    /// Creates a preference object via `hipblasLtMatmulPreferenceCreate`.
    pub fn new() -> Result<Self> {
        let f = fns()?;
        let mut raw = sys::HipblasLtMatmulPreference::default();
        unsafe {
            check(
                "hipblasLtMatmulPreferenceCreate",
                (f.hipblasLtMatmulPreferenceCreate)(&mut raw),
            )?;
        }
        Ok(Self { raw })
    }

    /// Sets the maximum workspace size in bytes via `hipblasLtMatmulPreferenceSetAttribute`.
    pub fn set_max_workspace(&mut self, bytes: usize) -> Result<()> {
        let f = fns()?;
        unsafe {
            check(
                "hipblasLtMatmulPreferenceSetAttribute(MaxWorkspaceBytes)",
                (f.hipblasLtMatmulPreferenceSetAttribute)(
                    self.raw,
                    sys::HipblasLtMatmulPreferenceAttr::MaxWorkspaceBytes,
                    &bytes as *const _ as *const c_void,
                    std::mem::size_of::<usize>(),
                ),
            )
        }
    }

    #[inline]
    /// Returns the raw `hipblasLtMatmulPreference_t`.
    pub fn raw(&self) -> sys::HipblasLtMatmulPreference {
        self.raw
    }
}

impl Drop for Preference {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.hipblasLtMatmulPreferenceDestroy)(self.raw);
            }
        }
    }
}

// ─── Heuristic + launch ─────────────────────────────────────────────────────

/// Queries up to `max_algos` ranked algorithms via `hipblasLtMatmulAlgoGetHeuristic`.
pub fn heuristics(
    blaslt: &BlasLt,
    desc: &MatmulDesc,
    a: &MatrixLayout,
    b: &MatrixLayout,
    c: &MatrixLayout,
    d: &MatrixLayout,
    pref: &Preference,
    max_algos: usize,
) -> Result<Vec<sys::HipblasLtMatmulHeuristicResult>> {
    if max_algos == 0 {
        return Ok(Vec::new());
    }
    let f = fns()?;
    let mut out = vec![sys::HipblasLtMatmulHeuristicResult::default(); max_algos];
    let mut returned: i32 = 0;
    unsafe {
        check(
            "hipblasLtMatmulAlgoGetHeuristic",
            (f.hipblasLtMatmulAlgoGetHeuristic)(
                blaslt.handle,
                desc.raw,
                a.raw,
                b.raw,
                c.raw,
                d.raw,
                pref.raw,
                max_algos as i32,
                out.as_mut_ptr(),
                &mut returned,
            ),
        )?;
    }
    out.truncate(returned.max(0) as usize);
    Ok(out)
}

/// Queries the best-ranked algorithm via `hipblasLtMatmulAlgoGetHeuristic`. Errors if none is returned.
pub fn heuristic(
    blaslt: &BlasLt,
    desc: &MatmulDesc,
    a: &MatrixLayout,
    b: &MatrixLayout,
    c: &MatrixLayout,
    d: &MatrixLayout,
    pref: &Preference,
) -> Result<sys::HipblasLtMatmulHeuristicResult> {
    let mut all = heuristics(blaslt, desc, a, b, c, d, pref, 1)?;
    all.pop().ok_or(Error::Other(
        "hipblasLtMatmulAlgoGetHeuristic: no algorithms returned",
    ))
}

/// Execute `D = alpha · op(A) · op(B) + beta · C`.
///
/// # Safety
/// All descriptor / layout dimensions must be consistent with the underlying
/// device pointers and the host scalars.
pub unsafe fn matmul(
    blaslt: &BlasLt,
    desc: &MatmulDesc,
    alpha: &[u8],
    beta: &[u8],
    a_ptr: HipDeviceptr,
    a_layout: &MatrixLayout,
    b_ptr: HipDeviceptr,
    b_layout: &MatrixLayout,
    c_ptr: HipDeviceptr,
    c_layout: &MatrixLayout,
    d_ptr: HipDeviceptr,
    d_layout: &MatrixLayout,
    algo: Option<&sys::HipblasLtMatmulHeuristicResult>,
    workspace: Option<&mut DeviceBuf<u8>>,
    stream: &Stream,
) -> Result<()> {
    let f = fns()?;
    let algo_ptr = algo
        .map(|a| &a.algo as *const _)
        .unwrap_or(std::ptr::null());
    let (ws_ptr, ws_bytes) = match workspace {
        Some(w) => (w.device_ptr() as *mut c_void, w.byte_len()),
        None => (std::ptr::null_mut(), 0),
    };
    check(
        "hipblasLtMatmul",
        (f.hipblasLtMatmul)(
            blaslt.handle,
            desc.raw,
            alpha.as_ptr() as *const c_void,
            a_ptr as *const c_void,
            a_layout.raw,
            b_ptr as *const c_void,
            b_layout.raw,
            beta.as_ptr() as *const c_void,
            c_ptr as *const c_void,
            c_layout.raw,
            d_ptr as *mut c_void,
            d_layout.raw,
            algo_ptr,
            ws_ptr,
            ws_bytes,
            stream.raw(),
        ),
    )
}
