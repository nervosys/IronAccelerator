//! hipBLAS — dense Level 3 matmul. We bind the legacy handle API because
//! that's what's stable across rocm 6.x; hipBLASLt (the FP8-era front-end)
//! lives in [`crate::hipblaslt`].

use crate::hip::HipStream;
use crate::loader::{sym, sym_opt, try_load, LoadError, LoaderResult};
use libloading::Library;
use std::ffi::{c_int, c_void};
use std::sync::{LazyLock, OnceLock};

#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct HipblasHandle(pub *mut c_void);
unsafe impl Send for HipblasHandle {}
unsafe impl Sync for HipblasHandle {}

ffi_code! {
    /// `hipblasStatus_t` (`hipblas-common.h`). Shared by hipBLAS and hipBLASLt.
    pub struct HipblasStatus {
        Success = 0,
        NotInitialized = 1,
        AllocFailed = 2,
        InvalidValue = 3,
        MappingError = 4,
        ExecutionFailed = 5,
        InternalError = 6,
        NotSupported = 7,
        ArchMismatch = 8,
        HandleIsNullptr = 9,
        InvalidEnum = 10,
        Unknown = 11,
    }
}
impl HipblasStatus {
    #[inline]
    pub fn ok(self) -> Result<(), Self> {
        if self == Self::Success {
            Ok(())
        } else {
            Err(self)
        }
    }
    #[inline]
    pub fn is_ok(self) -> bool {
        self == Self::Success
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug)]
pub enum HipblasOp {
    N = 111,
    T = 112,
    C = 113,
}

/// `hipDataType` (HIP `library_types.h`).
#[repr(u32)]
#[derive(Copy, Clone, Debug)]
pub enum HipblasDataType {
    R16F = 2,
    R32F = 0,
    R64F = 1,
    R16BF = 14,
    R8I = 3,
    R32I = 10,
    R8F_E4M3 = 28,
    R8F_E5M2 = 29,
    /// FP8 E4M3 "FNUZ" variant used natively by MI300 (gfx942).
    R8F_E4M3_FNUZ = 1000,
    /// FP8 E5M2 "FNUZ" variant used natively by MI300 (gfx942).
    R8F_E5M2_FNUZ = 1001,
}

/// `hipblasComputeType_t` (`hipblas-common.h`), shared by hipBLAS
/// (`hipblasGemmEx`) and hipBLASLt. Numbered independently of
/// [`HipblasDataType`]: `0` is `HIP_R_32F` there but `HIPBLAS_COMPUTE_16F` here.
#[repr(u32)]
#[derive(Copy, Clone, Debug)]
pub enum HipblasComputeType {
    F16 = 0,
    F16Pedantic = 1,
    F32 = 2,
    F32Pedantic = 3,
    F32FastF16 = 4,
    F32FastBF16 = 5,
    F32FastTF32 = 6,
    F64 = 7,
    F64Pedantic = 8,
    I32 = 9,
    I32Pedantic = 10,
    F32Fast8fFnuz = 100,
    F32Fast8bfFnuz = 101,
    F32Fast8f8bfFnuz = 102,
    F32Fast8bf8fFnuz = 103,
}

/// `HIPBLAS_GEMM_DEFAULT`, the only member of `hipblasGemmAlgo_t`.
pub const HIPBLAS_GEMM_DEFAULT: u32 = 160;

#[allow(clippy::type_complexity)]
pub struct HipblasFns {
    pub hipblasCreate: unsafe extern "C" fn(*mut HipblasHandle) -> HipblasStatus,
    pub hipblasDestroy: unsafe extern "C" fn(HipblasHandle) -> HipblasStatus,
    pub hipblasSetStream: unsafe extern "C" fn(HipblasHandle, HipStream) -> HipblasStatus,
    pub hipblasGetStream: unsafe extern "C" fn(HipblasHandle, *mut HipStream) -> HipblasStatus,
    /// Added after hipBLAS 3.2 (ROCm 7.2); `None` on releases without it.
    pub hipblasGetVersion: Option<unsafe extern "C" fn(HipblasHandle, *mut c_int) -> HipblasStatus>,

    pub hipblasSgemm: unsafe extern "C" fn(
        HipblasHandle,
        HipblasOp,
        HipblasOp,
        c_int,
        c_int,
        c_int,
        *const f32,
        *const f32,
        c_int,
        *const f32,
        c_int,
        *const f32,
        *mut f32,
        c_int,
    ) -> HipblasStatus,

    pub hipblasDgemm: unsafe extern "C" fn(
        HipblasHandle,
        HipblasOp,
        HipblasOp,
        c_int,
        c_int,
        c_int,
        *const f64,
        *const f64,
        c_int,
        *const f64,
        c_int,
        *const f64,
        *mut f64,
        c_int,
    ) -> HipblasStatus,

    /// General ex path — supports mixed-precision matmul (bf16/fp16 in/out,
    /// fp32 compute), the path most modern workloads use.
    pub hipblasGemmEx: unsafe extern "C" fn(
        HipblasHandle,
        HipblasOp,
        HipblasOp,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        HipblasDataType,
        c_int,
        *const c_void,
        HipblasDataType,
        c_int,
        *const c_void,
        *mut c_void,
        HipblasDataType,
        c_int,
        HipblasComputeType,
        u32, // algo
    ) -> HipblasStatus,
}

static LIB: LazyLock<LoaderResult<Library>> = LazyLock::new(|| {
    try_load(&[
        "libhipblas.so",
        "libhipblas.so.3",
        "libhipblas.so.2",
        "hipblas.dll",
    ])
});
static FNS: OnceLock<LoaderResult<HipblasFns>> = OnceLock::new();

fn load_fns(lib: &Library) -> LoaderResult<HipblasFns> {
    macro_rules! g {
        ($s:ident) => {
            sym(lib, "hipblas", stringify!($s))?
        };
    }
    unsafe {
        Ok(HipblasFns {
            hipblasCreate: g!(hipblasCreate),
            hipblasDestroy: g!(hipblasDestroy),
            hipblasSetStream: g!(hipblasSetStream),
            hipblasGetStream: g!(hipblasGetStream),
            hipblasGetVersion: sym_opt(lib, "hipblasGetVersion"),
            hipblasSgemm: g!(hipblasSgemm),
            hipblasDgemm: g!(hipblasDgemm),
            hipblasGemmEx: g!(hipblasGemmEx),
        })
    }
}

pub fn fns() -> Result<&'static HipblasFns, &'static LoadError> {
    FNS.get_or_init(|| {
        let lib = LIB.as_ref().map_err(clone_err)?;
        load_fns(lib)
    })
    .as_ref()
}

pub fn is_available() -> bool {
    fns().is_ok()
}

fn clone_err(e: &LoadError) -> LoadError {
    match e {
        LoadError::LibraryNotFound { tried, last } => LoadError::LibraryNotFound {
            tried: tried.clone(),
            last: last.clone(),
        },
        LoadError::SymbolMissing { lib, symbol, err } => LoadError::SymbolMissing {
            lib,
            symbol,
            err: err.clone(),
        },
    }
}
