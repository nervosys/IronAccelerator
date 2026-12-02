//! MIOpen FFI — AMD's cuDNN analogue for convolution, activation, and
//! tensor descriptors on ROCm 6.x.
//!
//! Values mirror ROCm's `miopen/miopen.h`. Loaded dynamically from
//! `libMIOpen.so` / `MIOpen.dll` on first use.

use crate::hip::HipStream;
use crate::loader::{sym, try_load, LoadError, LoaderResult};
use libloading::Library;
use std::ffi::{c_int, c_void};
use std::sync::{LazyLock, OnceLock};

#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MiopenHandle(pub *mut c_void);
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MiopenTensorDescriptor(pub *mut c_void);
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MiopenConvolutionDescriptor(pub *mut c_void);
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MiopenActivationDescriptor(pub *mut c_void);

unsafe impl Send for MiopenHandle {}
unsafe impl Sync for MiopenHandle {}
unsafe impl Send for MiopenTensorDescriptor {}
unsafe impl Sync for MiopenTensorDescriptor {}
unsafe impl Send for MiopenConvolutionDescriptor {}
unsafe impl Sync for MiopenConvolutionDescriptor {}
unsafe impl Send for MiopenActivationDescriptor {}
unsafe impl Sync for MiopenActivationDescriptor {}

ffi_code! {
    /// `miopenStatus_t` (`miopen/miopen.h`).
    pub struct MiopenStatus {
        Success = 0,
        NotInitialized = 1,
        InvalidValue = 2,
        BadParm = 3,
        AllocFailed = 4,
        InternalError = 5,
        NotImplemented = 6,
        UnknownError = 7,
        UnsupportedOp = 8,
        RedirectToHip = 9,
        VersionMismatch = 10,
    }
}

impl MiopenStatus {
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

/// `miopenDataType_t` (`miopen/miopen.h`). Note that 4 is intentionally
/// omitted in upstream MIOpen (`miopenInt8x4` was retired).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MiopenDataType {
    Half = 0,
    Float = 1,
    Int32 = 2,
    Int8 = 3,
    BFloat16 = 5,
    Double = 6,
    Float8Fnuz = 7,
    BFloat8Fnuz = 8,
    Int64 = 9,
}

/// `miopenConvolutionMode_t` (`miopen/miopen.h`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MiopenConvolutionMode {
    Convolution = 0,
    Transpose = 1,
    GroupConv = 2,
    Depthwise = 3,
}

/// `miopenActivationMode_t` (`miopen/miopen.h`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MiopenActivationMode {
    Passthru = 0,
    Logistic = 1,
    Tanh = 2,
    Relu = 3,
    SoftRelu = 4,
    Abs = 5,
    Power = 6,
    ClippedRelu = 7,
    LeakyRelu = 8,
    Elu = 9,
    Clamp = 10,
}

#[allow(clippy::type_complexity)]
pub struct MiopenFns {
    pub miopenCreate: unsafe extern "C" fn(*mut MiopenHandle) -> MiopenStatus,
    pub miopenDestroy: unsafe extern "C" fn(MiopenHandle) -> MiopenStatus,
    pub miopenSetStream: unsafe extern "C" fn(MiopenHandle, HipStream) -> MiopenStatus,
    pub miopenGetStream: unsafe extern "C" fn(MiopenHandle, *mut HipStream) -> MiopenStatus,
    pub miopenGetVersion: unsafe extern "C" fn(*mut usize, *mut usize, *mut usize) -> MiopenStatus,

    pub miopenCreateTensorDescriptor:
        unsafe extern "C" fn(*mut MiopenTensorDescriptor) -> MiopenStatus,
    pub miopenDestroyTensorDescriptor: unsafe extern "C" fn(MiopenTensorDescriptor) -> MiopenStatus,
    pub miopenSet4dTensorDescriptor: unsafe extern "C" fn(
        MiopenTensorDescriptor,
        MiopenDataType,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> MiopenStatus,
    pub miopenGet4dTensorDescriptor: unsafe extern "C" fn(
        MiopenTensorDescriptor,
        *mut MiopenDataType,
        *mut c_int,
        *mut c_int,
        *mut c_int,
        *mut c_int,
        *mut c_int,
        *mut c_int,
        *mut c_int,
        *mut c_int,
    ) -> MiopenStatus,

    pub miopenCreateConvolutionDescriptor:
        unsafe extern "C" fn(*mut MiopenConvolutionDescriptor) -> MiopenStatus,
    pub miopenDestroyConvolutionDescriptor:
        unsafe extern "C" fn(MiopenConvolutionDescriptor) -> MiopenStatus,
    pub miopenInitConvolutionDescriptor: unsafe extern "C" fn(
        MiopenConvolutionDescriptor,
        MiopenConvolutionMode,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> MiopenStatus,

    pub miopenCreateActivationDescriptor:
        unsafe extern "C" fn(*mut MiopenActivationDescriptor) -> MiopenStatus,
    pub miopenDestroyActivationDescriptor:
        unsafe extern "C" fn(MiopenActivationDescriptor) -> MiopenStatus,
    pub miopenSetActivationDescriptor: unsafe extern "C" fn(
        MiopenActivationDescriptor,
        MiopenActivationMode,
        f64,
        f64,
        f64,
    ) -> MiopenStatus,
}

static LIB: LazyLock<LoaderResult<Library>> =
    LazyLock::new(|| try_load(&["libMIOpen.so", "libMIOpen.so.1", "MIOpen.dll"]));
static FNS: OnceLock<LoaderResult<MiopenFns>> = OnceLock::new();

fn load_fns(lib: &Library) -> LoaderResult<MiopenFns> {
    macro_rules! g {
        ($s:ident) => {
            sym(lib, "miopen", stringify!($s))?
        };
    }
    unsafe {
        Ok(MiopenFns {
            miopenCreate: g!(miopenCreate),
            miopenDestroy: g!(miopenDestroy),
            miopenSetStream: g!(miopenSetStream),
            miopenGetStream: g!(miopenGetStream),
            miopenGetVersion: g!(miopenGetVersion),
            miopenCreateTensorDescriptor: g!(miopenCreateTensorDescriptor),
            miopenDestroyTensorDescriptor: g!(miopenDestroyTensorDescriptor),
            miopenSet4dTensorDescriptor: g!(miopenSet4dTensorDescriptor),
            miopenGet4dTensorDescriptor: g!(miopenGet4dTensorDescriptor),
            miopenCreateConvolutionDescriptor: g!(miopenCreateConvolutionDescriptor),
            miopenDestroyConvolutionDescriptor: g!(miopenDestroyConvolutionDescriptor),
            miopenInitConvolutionDescriptor: g!(miopenInitConvolutionDescriptor),
            miopenCreateActivationDescriptor: g!(miopenCreateActivationDescriptor),
            miopenDestroyActivationDescriptor: g!(miopenDestroyActivationDescriptor),
            miopenSetActivationDescriptor: g!(miopenSetActivationDescriptor),
        })
    }
}

pub fn fns() -> Result<&'static MiopenFns, &'static LoadError> {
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
