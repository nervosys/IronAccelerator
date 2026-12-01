//! NVENCODE — NVIDIA's fixed-function video encode engines (NVENC), via the
//! stock `nvEncodeAPI` library (`libnvidia-encode.so.1` / `nvEncodeAPI64.dll`,
//! shipped with the display driver, not the CUDA toolkit).
//!
//! Bound against `nvEncodeAPI.h` **13.1** (`NVENCAPI_MAJOR_VERSION` 13,
//! `NVENCAPI_MINOR_VERSION` 1) as redistributed in FFmpeg's
//! `nv-codec-headers`. Every enum value, GUID, struct-version macro and
//! struct layout below was evaluated from that header by a C compiler for
//! `x86_64-pc-windows-msvc` and `x86_64-linux-gnu` (identical for every
//! struct bound here); the `layout_tests` module pins the results.
//!
//! The library exports only two symbols: [`NvencFns::NvEncodeAPIGetMaxSupportedVersion`]
//! and [`NvencFns::NvEncodeAPICreateInstance`]. Everything else is reached
//! through the [`NV_ENCODE_API_FUNCTION_LIST`] the latter fills in. [`api`]
//! does that once per process and refuses to hand out the table when the
//! installed driver supports an older API than [`NVENCAPI_VERSION`].
//!
//! Every versioned struct's `version` field must be set to its `*_VER`
//! constant; several are `NVENCAPI_STRUCT_VERSION(n) | (1 << 31)`, exactly as
//! the header defines them.
//!
//! Two unions are larger than their `reserved` arrays suggest — sized here
//! from the header's members, not from the reserved length:
//! [`NV_ENC_CODEC_CONFIG`] is 1792 bytes (`NV_ENC_CONFIG_H264`), not
//! `reserved[320]` = 1280; [`NV_ENC_CODEC_PIC_PARAMS`] is 1544 bytes
//! (`NV_ENC_PIC_PARAMS_AV1`), not `reserved[256]` = 1024. Both are kept
//! opaque; presets fill the codec config, and per-picture codec params stay
//! zero (defaults) here.

use crate::loader::{sym, try_load, LoadError};
use libloading::Library;
use std::ffi::{c_char, c_int, c_void};
use std::sync::{LazyLock, OnceLock};

// ── versions ────────────────────────────────────────────────────────────────

/// `NVENCAPI_MAJOR_VERSION`.
pub const NVENCAPI_MAJOR_VERSION: u32 = 13;
/// `NVENCAPI_MINOR_VERSION`.
pub const NVENCAPI_MINOR_VERSION: u32 = 1;
/// `NVENCAPI_VERSION` = `major | (minor << 24)`.
pub const NVENCAPI_VERSION: u32 = NVENCAPI_MAJOR_VERSION | (NVENCAPI_MINOR_VERSION << 24);

/// `NVENCAPI_STRUCT_VERSION(ver)` =
/// `(uint32_t)NVENCAPI_VERSION | ((ver)<<16) | (0x7 << 28)`.
pub const fn NVENCAPI_STRUCT_VERSION(ver: u32) -> u32 {
    NVENCAPI_VERSION | (ver << 16) | (0x7 << 28)
}

pub const NV_ENC_CAPS_PARAM_VER: u32 = NVENCAPI_STRUCT_VERSION(1);
pub const NV_ENC_CREATE_INPUT_BUFFER_VER: u32 = NVENCAPI_STRUCT_VERSION(2);
pub const NV_ENC_CREATE_BITSTREAM_BUFFER_VER: u32 = NVENCAPI_STRUCT_VERSION(1);
pub const NV_ENC_RC_PARAMS_VER: u32 = NVENCAPI_STRUCT_VERSION(1);
pub const NV_ENC_CONFIG_VER: u32 = NVENCAPI_STRUCT_VERSION(9) | (1u32 << 31);
pub const NV_ENC_INITIALIZE_PARAMS_VER: u32 = NVENCAPI_STRUCT_VERSION(7) | (1u32 << 31);
pub const NV_ENC_PRESET_CONFIG_VER: u32 = NVENCAPI_STRUCT_VERSION(5) | (1u32 << 31);
pub const NV_ENC_PIC_PARAMS_VER: u32 = NVENCAPI_STRUCT_VERSION(7) | (1u32 << 31);
pub const NV_ENC_LOCK_BITSTREAM_VER: u32 = NVENCAPI_STRUCT_VERSION(2) | (1u32 << 31);
pub const NV_ENC_MAP_INPUT_RESOURCE_VER: u32 = NVENCAPI_STRUCT_VERSION(4);
pub const NV_ENC_REGISTER_RESOURCE_VER: u32 = NVENCAPI_STRUCT_VERSION(5);
pub const NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER: u32 = NVENCAPI_STRUCT_VERSION(1);
pub const NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER: u32 = NVENCAPI_STRUCT_VERSION(1);
pub const NV_ENCODE_API_FUNCTION_LIST_VER: u32 = NVENCAPI_STRUCT_VERSION(2);

/// `NVENC_INFINITE_GOPLENGTH`.
pub const NVENC_INFINITE_GOPLENGTH: u32 = 0xffff_ffff;
/// `NV_MAX_SEQ_HDR_LEN`.
pub const NV_MAX_SEQ_HDR_LEN: u32 = 512;

/// The version word `NvEncodeAPIGetMaxSupportedVersion` reports for the API
/// bound here: `(major << 4) | minor` ("the 4 least significant bits …
/// indicate the minor version and the rest … the major version").
pub const NVENCAPI_MAX_SUPPORTED_VERSION_WORD: u32 =
    (NVENCAPI_MAJOR_VERSION << 4) | NVENCAPI_MINOR_VERSION;

// ── GUID ────────────────────────────────────────────────────────────────────

/// `GUID` — Win32 layout (`Data1` is `unsigned long`, 32-bit on Windows; the
/// header's non-Windows definition uses `uint32_t`). 16 bytes, align 4.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct GUID {
    pub Data1: u32,
    pub Data2: u16,
    pub Data3: u16,
    pub Data4: [u8; 8],
}

impl GUID {
    pub const fn new(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> Self {
        Self {
            Data1: d1,
            Data2: d2,
            Data3: d3,
            Data4: d4,
        }
    }
}

// Values evaluated from nvEncodeAPI.h 13.1 (`static const GUID ...`).
pub const NV_ENC_CODEC_H264_GUID: GUID = GUID::new(
    0x6bc82762,
    0x4e63,
    0x4ca4,
    [0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf],
);
pub const NV_ENC_CODEC_HEVC_GUID: GUID = GUID::new(
    0x790cdc88,
    0x4522,
    0x4d7b,
    [0x94, 0x25, 0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x03],
);
pub const NV_ENC_CODEC_AV1_GUID: GUID = GUID::new(
    0x0a352289,
    0x0aa7,
    0x4759,
    [0x86, 0x2d, 0x5d, 0x15, 0xcd, 0x16, 0xd2, 0x54],
);
pub const NV_ENC_CODEC_PROFILE_AUTOSELECT_GUID: GUID = GUID::new(
    0xbfd6f8e7,
    0x233c,
    0x4341,
    [0x8b, 0x3e, 0x48, 0x18, 0x52, 0x38, 0x03, 0xf4],
);
pub const NV_ENC_H264_PROFILE_BASELINE_GUID: GUID = GUID::new(
    0x0727bcaa,
    0x78c4,
    0x4c83,
    [0x8c, 0x2f, 0xef, 0x3d, 0xff, 0x26, 0x7c, 0x6a],
);
pub const NV_ENC_H264_PROFILE_MAIN_GUID: GUID = GUID::new(
    0x60b5c1d4,
    0x67fe,
    0x4790,
    [0x94, 0xd5, 0xc4, 0x72, 0x6d, 0x7b, 0x6e, 0x6d],
);
pub const NV_ENC_H264_PROFILE_HIGH_GUID: GUID = GUID::new(
    0xe7cbc309,
    0x4f7a,
    0x4b89,
    [0xaf, 0x2a, 0xd5, 0x37, 0xc9, 0x2b, 0xe3, 0x10],
);
pub const NV_ENC_H264_PROFILE_HIGH_10_GUID: GUID = GUID::new(
    0x8f0c337e,
    0x186c,
    0x48e9,
    [0xa6, 0x9d, 0x7a, 0x83, 0x34, 0x08, 0x97, 0x58],
);
pub const NV_ENC_H264_PROFILE_HIGH_422_GUID: GUID = GUID::new(
    0xff3242e9,
    0x613c,
    0x4295,
    [0xa1, 0xe8, 0x2a, 0x7f, 0xe9, 0x4d, 0x81, 0x33],
);
pub const NV_ENC_H264_PROFILE_HIGH_444_GUID: GUID = GUID::new(
    0x7ac663cb,
    0xa598,
    0x4960,
    [0xb8, 0x44, 0x33, 0x9b, 0x26, 0x1a, 0x7d, 0x52],
);
pub const NV_ENC_H264_PROFILE_STEREO_GUID: GUID = GUID::new(
    0x40847bf5,
    0x33f7,
    0x4601,
    [0x90, 0x84, 0xe8, 0xfe, 0x3c, 0x1d, 0xb8, 0xb7],
);
pub const NV_ENC_H264_PROFILE_PROGRESSIVE_HIGH_GUID: GUID = GUID::new(
    0xb405afac,
    0xf32b,
    0x417b,
    [0x89, 0xc4, 0x9a, 0xbe, 0xed, 0x3e, 0x59, 0x78],
);
pub const NV_ENC_H264_PROFILE_CONSTRAINED_HIGH_GUID: GUID = GUID::new(
    0xaec1bd87,
    0xe85b,
    0x48f2,
    [0x84, 0xc3, 0x98, 0xbc, 0xa6, 0x28, 0x50, 0x72],
);
pub const NV_ENC_HEVC_PROFILE_MAIN_GUID: GUID = GUID::new(
    0xb514c39a,
    0xb55b,
    0x40fa,
    [0x87, 0x8f, 0xf1, 0x25, 0x3b, 0x4d, 0xfd, 0xec],
);
pub const NV_ENC_HEVC_PROFILE_MAIN10_GUID: GUID = GUID::new(
    0xfa4d2b6c,
    0x3a5b,
    0x411a,
    [0x80, 0x18, 0x0a, 0x3f, 0x5e, 0x3c, 0x9b, 0xe5],
);
pub const NV_ENC_HEVC_PROFILE_FREXT_GUID: GUID = GUID::new(
    0x51ec32b5,
    0x1b4c,
    0x453c,
    [0x9c, 0xbd, 0xb6, 0x16, 0xbd, 0x62, 0x13, 0x41],
);
pub const NV_ENC_AV1_PROFILE_MAIN_GUID: GUID = GUID::new(
    0x5f2a39f5,
    0xf14e,
    0x4f95,
    [0x9a, 0x9e, 0xb7, 0x6d, 0x56, 0x8f, 0xcf, 0x97],
);
pub const NV_ENC_PRESET_P1_GUID: GUID = GUID::new(
    0xfc0a8d3e,
    0x45f8,
    0x4cf8,
    [0x80, 0xc7, 0x29, 0x88, 0x71, 0x59, 0x0e, 0xbf],
);
pub const NV_ENC_PRESET_P2_GUID: GUID = GUID::new(
    0xf581cfb8,
    0x88d6,
    0x4381,
    [0x93, 0xf0, 0xdf, 0x13, 0xf9, 0xc2, 0x7d, 0xab],
);
pub const NV_ENC_PRESET_P3_GUID: GUID = GUID::new(
    0x36850110,
    0x3a07,
    0x441f,
    [0x94, 0xd5, 0x36, 0x70, 0x63, 0x1f, 0x91, 0xf6],
);
pub const NV_ENC_PRESET_P4_GUID: GUID = GUID::new(
    0x90a7b826,
    0xdf06,
    0x4862,
    [0xb9, 0xd2, 0xcd, 0x6d, 0x73, 0xa0, 0x86, 0x81],
);
pub const NV_ENC_PRESET_P5_GUID: GUID = GUID::new(
    0x21c6e6b4,
    0x297a,
    0x4cba,
    [0x99, 0x8f, 0xb6, 0xcb, 0xde, 0x72, 0xad, 0xe3],
);
pub const NV_ENC_PRESET_P6_GUID: GUID = GUID::new(
    0x8e75c279,
    0x6299,
    0x4ab6,
    [0x83, 0x02, 0x0b, 0x21, 0x5a, 0x33, 0x5c, 0xf5],
);
pub const NV_ENC_PRESET_P7_GUID: GUID = GUID::new(
    0x84848c12,
    0x6f71,
    0x4c13,
    [0x93, 0x1b, 0x53, 0xe2, 0x83, 0xf5, 0x79, 0x74],
);

// ── enums (nvEncodeAPI.h) ───────────────────────────────────────────────────

ffi_code! {
    /// `NVENCSTATUS` (values evaluated from the header by the C compiler).
    pub struct NVENCSTATUS {
        SUCCESS = 0,
        ERR_NO_ENCODE_DEVICE = 1,
        ERR_UNSUPPORTED_DEVICE = 2,
        ERR_INVALID_ENCODERDEVICE = 3,
        ERR_INVALID_DEVICE = 4,
        ERR_DEVICE_NOT_EXIST = 5,
        ERR_INVALID_PTR = 6,
        ERR_INVALID_EVENT = 7,
        ERR_INVALID_PARAM = 8,
        ERR_INVALID_CALL = 9,
        ERR_OUT_OF_MEMORY = 10,
        ERR_ENCODER_NOT_INITIALIZED = 11,
        ERR_UNSUPPORTED_PARAM = 12,
        ERR_LOCK_BUSY = 13,
        ERR_NOT_ENOUGH_BUFFER = 14,
        ERR_INVALID_VERSION = 15,
        ERR_MAP_FAILED = 16,
        ERR_NEED_MORE_INPUT = 17,
        ERR_ENCODER_BUSY = 18,
        ERR_EVENT_NOT_REGISTERD = 19,
        ERR_GENERIC = 20,
        ERR_INCOMPATIBLE_CLIENT_KEY = 21,
        ERR_UNIMPLEMENTED = 22,
        ERR_RESOURCE_REGISTER_FAILED = 23,
        ERR_RESOURCE_NOT_REGISTERED = 24,
        ERR_RESOURCE_NOT_MAPPED = 25,
        ERR_NEED_MORE_OUTPUT = 26,
    }
}

ffi_code! {
    /// `NV_ENC_BUFFER_FORMAT` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_BUFFER_FORMAT {
        UNDEFINED = 0,
        NV12 = 1,
        YV12 = 16,
        IYUV = 256,
        YUV444 = 4096,
        YUV420_10BIT = 0x00010000,
        YUV444_10BIT = 0x00100000,
        ARGB = 0x01000000,
        ARGB10 = 0x02000000,
        AYUV = 0x04000000,
        ABGR = 0x10000000,
        ABGR10 = 0x20000000,
        U8 = 0x40000000,
        NV16 = 0x40000001,
        P210 = 0x40000002,
    }
}

ffi_code! {
    /// `NV_ENC_CAPS` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_CAPS {
        NUM_MAX_BFRAMES = 0,
        SUPPORTED_RATECONTROL_MODES = 1,
        SUPPORT_FIELD_ENCODING = 2,
        SUPPORT_MONOCHROME = 3,
        SUPPORT_FMO = 4,
        SUPPORT_QPELMV = 5,
        SUPPORT_BDIRECT_MODE = 6,
        SUPPORT_CABAC = 7,
        SUPPORT_ADAPTIVE_TRANSFORM = 8,
        SUPPORT_STEREO_MVC = 9,
        NUM_MAX_TEMPORAL_LAYERS = 10,
        SUPPORT_HIERARCHICAL_PFRAMES = 11,
        SUPPORT_HIERARCHICAL_BFRAMES = 12,
        LEVEL_MAX = 13,
        LEVEL_MIN = 14,
        SEPARATE_COLOUR_PLANE = 15,
        WIDTH_MAX = 16,
        HEIGHT_MAX = 17,
        SUPPORT_TEMPORAL_SVC = 18,
        SUPPORT_DYN_RES_CHANGE = 19,
        SUPPORT_DYN_BITRATE_CHANGE = 20,
        SUPPORT_DYN_FORCE_CONSTQP = 21,
        SUPPORT_DYN_RCMODE_CHANGE = 22,
        SUPPORT_SUBFRAME_READBACK = 23,
        SUPPORT_CONSTRAINED_ENCODING = 24,
        SUPPORT_INTRA_REFRESH = 25,
        SUPPORT_CUSTOM_VBV_BUF_SIZE = 26,
        SUPPORT_DYNAMIC_SLICE_MODE = 27,
        SUPPORT_REF_PIC_INVALIDATION = 28,
        PREPROC_SUPPORT = 29,
        ASYNC_ENCODE_SUPPORT = 30,
        MB_NUM_MAX = 31,
        MB_PER_SEC_MAX = 32,
        SUPPORT_YUV444_ENCODE = 33,
        SUPPORT_LOSSLESS_ENCODE = 34,
        SUPPORT_SAO = 35,
        SUPPORT_MEONLY_MODE = 36,
        SUPPORT_LOOKAHEAD = 37,
        SUPPORT_TEMPORAL_AQ = 38,
        SUPPORT_10BIT_ENCODE = 39,
        NUM_MAX_LTR_FRAMES = 40,
        SUPPORT_WEIGHTED_PREDICTION = 41,
        DYNAMIC_QUERY_ENCODER_CAPACITY = 42,
        SUPPORT_BFRAME_REF_MODE = 43,
        SUPPORT_EMPHASIS_LEVEL_MAP = 44,
        WIDTH_MIN = 45,
        HEIGHT_MIN = 46,
        SUPPORT_MULTIPLE_REF_FRAMES = 47,
        SUPPORT_ALPHA_LAYER_ENCODING = 48,
        NUM_ENCODER_ENGINES = 49,
        SINGLE_SLICE_INTRA_REFRESH = 50,
        DISABLE_ENC_STATE_ADVANCE = 51,
        OUTPUT_RECON_SURFACE = 52,
        OUTPUT_BLOCK_STATS = 53,
        OUTPUT_ROW_STATS = 54,
        SUPPORT_TEMPORAL_FILTER = 55,
        SUPPORT_LOOKAHEAD_LEVEL = 56,
        SUPPORT_UNIDIRECTIONAL_B = 57,
        SUPPORT_MVHEVC_ENCODE = 58,
        SUPPORT_YUV422_ENCODE = 59,
        EXPOSED_COUNT = 60,
    }
}

ffi_code! {
    /// `NV_ENC_TUNING_INFO` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_TUNING_INFO {
        UNDEFINED = 0,
        HIGH_QUALITY = 1,
        LOW_LATENCY = 2,
        ULTRA_LOW_LATENCY = 3,
        LOSSLESS = 4,
        ULTRA_HIGH_QUALITY = 5,
        COUNT = 6,
    }
}

ffi_code! {
    /// `NV_ENC_PARAMS_RC_MODE` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_PARAMS_RC_MODE {
        CONSTQP = 0,
        VBR = 1,
        CBR = 2,
    }
}

ffi_code! {
    /// `NV_ENC_MULTI_PASS` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_MULTI_PASS {
        MULTI_PASS_DISABLED = 0,
        TWO_PASS_QUARTER_RESOLUTION = 1,
        TWO_PASS_FULL_RESOLUTION = 2,
    }
}

ffi_code! {
    /// `NV_ENC_PARAMS_FRAME_FIELD_MODE` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_PARAMS_FRAME_FIELD_MODE {
        FRAME = 1,
        FIELD = 2,
    }
}

ffi_code! {
    /// `NV_ENC_MV_PRECISION` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_MV_PRECISION {
        DEFAULT = 0,
        FULL_PEL = 1,
        HALF_PEL = 2,
        QUARTER_PEL = 3,
    }
}

ffi_code! {
    /// `NV_ENC_QP_MAP_MODE` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_QP_MAP_MODE {
        DISABLED = 0,
        EMPHASIS = 1,
        DELTA = 2,
        NV_ENC_QP_MAP = 3,
    }
}

ffi_code! {
    /// `NV_ENC_LOOKAHEAD_LEVEL` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_LOOKAHEAD_LEVEL {
        _0 = 0,
        _1 = 1,
        _2 = 2,
        _3 = 3,
        AUTOSELECT = 15,
    }
}

ffi_code! {
    /// `NV_ENC_OUTPUT_STATS_LEVEL` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_OUTPUT_STATS_LEVEL {
        NONE = 0,
        BLOCK_LEVEL = 1,
        ROW_LEVEL = 2,
    }
}

ffi_code! {
    /// `NV_ENC_SPLIT_ENCODE_MODE` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_SPLIT_ENCODE_MODE {
        AUTO_MODE = 0,
        AUTO_FORCED_MODE = 1,
        TWO_FORCED_MODE = 2,
        THREE_FORCED_MODE = 3,
        FOUR_FORCED_MODE = 4,
        DISABLE_MODE = 15,
    }
}

ffi_code! {
    /// `NV_ENC_PIC_STRUCT` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_PIC_STRUCT {
        FRAME = 1,
        FIELD_TOP_BOTTOM = 2,
        FIELD_BOTTOM_TOP = 3,
    }
}

ffi_code! {
    /// `NV_ENC_PIC_TYPE` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_PIC_TYPE {
        P = 0,
        B = 1,
        I = 2,
        IDR = 3,
        BI = 4,
        SKIPPED = 5,
        INTRA_REFRESH = 6,
        NONREF_P = 7,
        SWITCH = 8,
        UNKNOWN = 255,
    }
}

ffi_code! {
    /// `NV_ENC_PIC_FLAGS` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_PIC_FLAGS {
        FORCEINTRA = 1,
        FORCEIDR = 2,
        OUTPUT_SPSPPS = 4,
        EOS = 8,
        DISABLE_ENC_STATE_ADVANCE = 16,
        OUTPUT_RECON_FRAME = 32,
        PREQPDELTAMINQP = 64,
        PREQPDELTAMAXQP = 128,
    }
}

ffi_code! {
    /// `NV_ENC_MEMORY_HEAP` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_MEMORY_HEAP {
        AUTOSELECT = 0,
        VID = 1,
        SYSMEM_CACHED = 2,
        SYSMEM_UNCACHED = 3,
    }
}

ffi_code! {
    /// `NV_ENC_INPUT_RESOURCE_TYPE` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_INPUT_RESOURCE_TYPE {
        DIRECTX = 0,
        CUDADEVICEPTR = 1,
        CUDAARRAY = 2,
        OPENGL_TEX = 3,
    }
}

ffi_code! {
    /// `NV_ENC_BUFFER_USAGE` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_BUFFER_USAGE {
        INPUT_IMAGE = 0,
        OUTPUT_MOTION_VECTOR = 1,
        OUTPUT_BITSTREAM = 2,
        OUTPUT_RECON = 4,
    }
}

ffi_code! {
    /// `NV_ENC_DEVICE_TYPE` (values evaluated from the header by the C compiler).
    pub struct NV_ENC_DEVICE_TYPE {
        DIRECTX = 0,
        CUDA = 1,
        OPENGL = 2,
    }
}

// ── structs ─────────────────────────────────────────────────────────────────

/// `Default` = all-zero bytes, which every "reserved, must be 0 / NULL" field
/// requires and which is valid for every field type used here.
macro_rules! zeroed_default {
    ($($t:ident),*) => {$(
        impl Default for $t {
            fn default() -> Self {
                // SAFETY: every field is an integer, raw pointer, Option<fn>,
                // GUID, `u32` newtype or array/struct of those.
                unsafe { std::mem::zeroed() }
            }
        }
    )*};
}

/// `NV_ENC_INPUT_PTR` (`void *`).
pub type NV_ENC_INPUT_PTR = *mut c_void;
/// `NV_ENC_OUTPUT_PTR` (`void *`).
pub type NV_ENC_OUTPUT_PTR = *mut c_void;
/// `NV_ENC_REGISTERED_PTR` (`void *`).
pub type NV_ENC_REGISTERED_PTR = *mut c_void;
/// `NV_ENC_CUSTREAM_PTR` (`void *`, pointer to a `CUstream`).
pub type NV_ENC_CUSTREAM_PTR = *mut c_void;

/// `NV_ENC_CAPS_PARAM` — `nvEncGetEncodeCaps` query.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NV_ENC_CAPS_PARAM {
    pub version: u32,
    pub capsToQuery: NV_ENC_CAPS,
    pub reserved: [u32; 62],
}

/// `NV_ENC_CREATE_INPUT_BUFFER` — `nvEncCreateInputBuffer`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NV_ENC_CREATE_INPUT_BUFFER {
    pub version: u32,
    pub width: u32,
    pub height: u32,
    pub memoryHeap: NV_ENC_MEMORY_HEAP,
    pub bufferFmt: NV_ENC_BUFFER_FORMAT,
    pub reserved: u32,
    pub inputBuffer: NV_ENC_INPUT_PTR,
    pub pSysMemBuffer: *mut c_void,
    pub reserved1: [u32; 58],
    pub reserved2: [*mut c_void; 63],
}

/// `NV_ENC_CREATE_BITSTREAM_BUFFER` — `nvEncCreateBitstreamBuffer`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NV_ENC_CREATE_BITSTREAM_BUFFER {
    pub version: u32,
    pub size: u32,
    pub memoryHeap: NV_ENC_MEMORY_HEAP,
    pub reserved: u32,
    pub bitstreamBuffer: NV_ENC_OUTPUT_PTR,
    pub bitstreamBufferPtr: *mut c_void,
    pub reserved1: [u32; 58],
    pub reserved2: [*mut c_void; 64],
}

/// `NV_ENC_QP`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NV_ENC_QP {
    pub qpInterP: u32,
    pub qpInterB: u32,
    pub qpIntra: u32,
}

/// `NV_ENC_RC_PARAMS`. `bitfields` packs, LSB first: `enableMinQP:1`,
/// `enableMaxQP:1`, `enableInitialRCQP:1`, `enableAQ:1`, `reservedBitField1:1`,
/// `enableLookahead:1`, `disableIadapt:1`, `disableBadapt:1`,
/// `enableTemporalAQ:1`, `zeroReorderDelay:1`, `enableNonRefP:1`,
/// `strictGOPTarget:1`, `aqStrength:4`, `enableExtLookahead:1`,
/// `reservedBitFields:15`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NV_ENC_RC_PARAMS {
    pub version: u32,
    pub rateControlMode: NV_ENC_PARAMS_RC_MODE,
    pub constQP: NV_ENC_QP,
    pub averageBitRate: u32,
    pub maxBitRate: u32,
    pub vbvBufferSize: u32,
    pub vbvInitialDelay: u32,
    pub bitfields: u32,
    pub minQP: NV_ENC_QP,
    pub maxQP: NV_ENC_QP,
    pub initialRCQP: NV_ENC_QP,
    pub temporallayerIdxMask: u32,
    pub temporalLayerQP: [u8; 8],
    pub targetQuality: u8,
    pub targetQualityLSB: u8,
    pub lookaheadDepth: u16,
    pub lowDelayKeyFrameScale: u8,
    pub yDcQPIndexOffset: i8,
    pub uDcQPIndexOffset: i8,
    pub vDcQPIndexOffset: i8,
    pub qpMapMode: NV_ENC_QP_MAP_MODE,
    pub multiPass: NV_ENC_MULTI_PASS,
    pub alphaLayerBitrateRatio: u32,
    pub cbQPIndexOffset: i8,
    pub crQPIndexOffset: i8,
    pub reserved2: u16,
    pub lookaheadLevel: NV_ENC_LOOKAHEAD_LEVEL,
    pub viewBitrateRatios: [u8; 7],
    pub reserved3: u8,
    pub reserved1: u32,
}

/// `NV_ENC_CODEC_CONFIG` — union of `NV_ENC_CONFIG_H264` / `_HEVC` / `_AV1` /
/// `_H264_MEONLY` / `_HEVC_MEONLY` / `reserved[320]`, kept opaque. 1792 bytes
/// (the H.264 member), align 8.
#[repr(C, align(8))]
#[derive(Copy, Clone)]
pub struct NV_ENC_CODEC_CONFIG(pub [u32; 448]);

/// `NV_ENC_CONFIG` — encoder configuration (returned by
/// `nvEncGetEncodePresetConfigEx`, passed via `NV_ENC_INITIALIZE_PARAMS`).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NV_ENC_CONFIG {
    pub version: u32,
    pub profileGUID: GUID,
    pub gopLength: u32,
    pub frameIntervalP: i32,
    pub monoChromeEncoding: u32,
    pub frameFieldMode: NV_ENC_PARAMS_FRAME_FIELD_MODE,
    pub mvPrecision: NV_ENC_MV_PRECISION,
    pub rcParams: NV_ENC_RC_PARAMS,
    pub encodeCodecConfig: NV_ENC_CODEC_CONFIG,
    pub reserved: [u32; 278],
    pub reserved2: [*mut c_void; 64],
}

/// `NV_ENC_PRESET_CONFIG` — out struct of `nvEncGetEncodePresetConfigEx`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NV_ENC_PRESET_CONFIG {
    pub version: u32,
    pub reserved: u32,
    pub presetCfg: NV_ENC_CONFIG,
    pub reserved1: [u32; 256],
    pub reserved2: [*mut c_void; 64],
}

/// `NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE`. `bitfields` packs, LSB
/// first: `numCandsPerBlk16x16:4`, `numCandsPerBlk16x8:4`,
/// `numCandsPerBlk8x16:4`, `numCandsPerBlk8x8:4`, `numCandsPerSb:8`,
/// `reserved:8`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE {
    pub bitfields: u32,
    pub reserved1: [u32; 3],
}

/// `NV_ENC_INITIALIZE_PARAMS` — `nvEncInitializeEncoder`. `bitfields` packs,
/// LSB first: `reportSliceOffsets:1`, `enableSubFrameWrite:1`,
/// `enableExternalMEHints:1`, `enableMEOnlyMode:1`,
/// `enableWeightedPrediction:1`, `splitEncodeMode:4`,
/// `enableOutputInVidmem:1`, `enableReconFrameOutput:1`,
/// `enableOutputStats:1`, `enableUniDirectionalB:1`, `reservedBitFields:19`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NV_ENC_INITIALIZE_PARAMS {
    pub version: u32,
    pub encodeGUID: GUID,
    pub presetGUID: GUID,
    pub encodeWidth: u32,
    pub encodeHeight: u32,
    pub darWidth: u32,
    pub darHeight: u32,
    pub frameRateNum: u32,
    pub frameRateDen: u32,
    pub enableEncodeAsync: u32,
    pub enablePTD: u32,
    pub bitfields: u32,
    pub privDataSize: u32,
    pub reserved: u32,
    pub privData: *mut c_void,
    pub encodeConfig: *mut NV_ENC_CONFIG,
    pub maxEncodeWidth: u32,
    pub maxEncodeHeight: u32,
    pub maxMEHintCountsPerBlock: [NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE; 2],
    pub tuningInfo: NV_ENC_TUNING_INFO,
    pub bufferFormat: NV_ENC_BUFFER_FORMAT,
    pub numStateBuffers: u32,
    pub outputStatsLevel: NV_ENC_OUTPUT_STATS_LEVEL,
    pub reserved1: [u32; 284],
    pub reserved2: [*mut c_void; 64],
}

/// `NV_ENC_CODEC_PIC_PARAMS` — union of `NV_ENC_PIC_PARAMS_H264` / `_HEVC` /
/// `_AV1` / `reserved[256]`, kept opaque. 1544 bytes (the AV1 member), align 8.
#[repr(C, align(8))]
#[derive(Copy, Clone)]
pub struct NV_ENC_CODEC_PIC_PARAMS(pub [u32; 386]);

/// `NV_ENC_PIC_PARAMS` — `nvEncEncodePicture`. `meExternalHints` /
/// `meExternalSbHints` point to `NVENC_EXTERNAL_ME_HINT` /
/// `NVENC_EXTERNAL_ME_SB_HINT`, not bound here (leave null).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NV_ENC_PIC_PARAMS {
    pub version: u32,
    pub inputWidth: u32,
    pub inputHeight: u32,
    pub inputPitch: u32,
    pub encodePicFlags: u32,
    pub frameIdx: u32,
    pub inputTimeStamp: u64,
    pub inputDuration: u64,
    pub inputBuffer: NV_ENC_INPUT_PTR,
    pub outputBitstream: NV_ENC_OUTPUT_PTR,
    pub completionEvent: *mut c_void,
    pub bufferFmt: NV_ENC_BUFFER_FORMAT,
    pub pictureStruct: NV_ENC_PIC_STRUCT,
    pub pictureType: NV_ENC_PIC_TYPE,
    pub codecPicParams: NV_ENC_CODEC_PIC_PARAMS,
    pub meHintCountsPerBlock: [NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE; 2],
    pub meExternalHints: *mut c_void,
    pub reserved2: [u32; 7],
    pub reserved5: [*mut c_void; 2],
    pub qpDeltaMap: *mut i8,
    pub qpDeltaMapSize: u32,
    pub reservedBitFields: u32,
    pub meHintRefPicDist: [u16; 2],
    pub diffPicNumHint: i32,
    pub alphaBuffer: NV_ENC_INPUT_PTR,
    pub meExternalSbHints: *mut c_void,
    pub meSbHintsCount: u32,
    pub stateBufferIdx: u32,
    pub outputReconBuffer: NV_ENC_OUTPUT_PTR,
    pub reserved3: [u32; 284],
    pub reserved6: [*mut c_void; 57],
}

/// `NV_ENC_LOCK_BITSTREAM` — `nvEncLockBitstream`. `bitfields` packs, LSB
/// first: `doNotWait:1` (in), `ltrFrame:1` (out), `getRCStats:1` (in),
/// `reservedBitFields:29`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NV_ENC_LOCK_BITSTREAM {
    pub version: u32,
    pub bitfields: u32,
    pub outputBitstream: *mut c_void,
    pub sliceOffsets: *mut u32,
    pub frameIdx: u32,
    pub hwEncodeStatus: u32,
    pub numSlices: u32,
    pub bitstreamSizeInBytes: u32,
    pub outputTimeStamp: u64,
    pub outputDuration: u64,
    pub bitstreamBufferPtr: *mut c_void,
    pub pictureType: NV_ENC_PIC_TYPE,
    pub pictureStruct: NV_ENC_PIC_STRUCT,
    pub frameAvgQP: u32,
    pub frameSatd: u32,
    pub ltrFrameIdx: u32,
    pub ltrFrameBitmap: u32,
    pub temporalId: u32,
    pub intraMBCount: u32,
    pub interMBCount: u32,
    pub averageMVX: i32,
    pub averageMVY: i32,
    pub alphaLayerSizeInBytes: u32,
    pub outputStatsPtrSize: u32,
    pub reserved: u32,
    pub outputStatsPtr: *mut c_void,
    pub frameIdxDisplay: u32,
    pub reserved1: [u32; 219],
    pub reserved2: [*mut c_void; 63],
    pub reservedInternal: [u32; 8],
}

/// `NV_ENC_MAP_INPUT_RESOURCE` — `nvEncMapInputResource`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NV_ENC_MAP_INPUT_RESOURCE {
    pub version: u32,
    pub subResourceIndex: u32,
    pub inputResource: *mut c_void,
    pub registeredResource: NV_ENC_REGISTERED_PTR,
    pub mappedResource: NV_ENC_INPUT_PTR,
    pub mappedBufferFmt: NV_ENC_BUFFER_FORMAT,
    pub reserved1: [u32; 251],
    pub reserved2: [*mut c_void; 63],
}

/// `NV_ENC_REGISTER_RESOURCE` — `nvEncRegisterResource`. `pInputFencePoint`
/// points to a D3D12 fence struct, not bound here (leave null).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NV_ENC_REGISTER_RESOURCE {
    pub version: u32,
    pub resourceType: NV_ENC_INPUT_RESOURCE_TYPE,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub subResourceIndex: u32,
    pub resourceToRegister: *mut c_void,
    pub registeredResource: NV_ENC_REGISTERED_PTR,
    pub bufferFormat: NV_ENC_BUFFER_FORMAT,
    pub bufferUsage: NV_ENC_BUFFER_USAGE,
    pub pInputFencePoint: *mut c_void,
    pub chromaOffset: [u32; 2],
    pub chromaOffsetIn: [u32; 2],
    pub reserved1: [u32; 244],
    pub reserved2: [*mut c_void; 61],
}

/// `NV_ENC_SEQUENCE_PARAM_PAYLOAD` — `nvEncGetSequenceParams`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NV_ENC_SEQUENCE_PARAM_PAYLOAD {
    pub version: u32,
    pub inBufferSize: u32,
    pub spsId: u32,
    pub ppsId: u32,
    pub spsppsBuffer: *mut c_void,
    pub outSPSPPSPayloadSize: *mut u32,
    pub reserved: [u32; 250],
    pub reserved2: [*mut c_void; 64],
}

/// `NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS` — `nvEncOpenEncodeSessionEx`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS {
    pub version: u32,
    pub deviceType: NV_ENC_DEVICE_TYPE,
    pub device: *mut c_void,
    pub reserved: *mut c_void,
    pub apiVersion: u32,
    pub reserved1: [u32; 253],
    pub reserved2: [*mut c_void; 64],
}

// ── function list ───────────────────────────────────────────────────────────
//
// Signatures follow the `PNVENC*` typedefs of nvEncodeAPI.h. Parameters that
// point to structs this module does not model (NV_ENC_LOCK_INPUT_BUFFER,
// NV_ENC_STAT, NV_ENC_EVENT_PARAMS, NV_ENC_RECONFIGURE_PARAMS,
// NV_ENC_CREATE_MV_BUFFER, NV_ENC_MEONLY_PARAMS,
// NV_ENC_RESTORE_ENCODER_STATE_PARAMS, NV_ENC_LOOKAHEAD_PIC_PARAMS) are
// typed `*mut c_void` — same ABI, no invented layout.

type Enc = *mut c_void;

/// `NV_ENCODE_API_FUNCTION_LIST` — filled by `NvEncodeAPICreateInstance`.
/// 2552 bytes: 2 × `u32` + 43 function pointers + `reserved1` + `reserved2[275]`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NV_ENCODE_API_FUNCTION_LIST {
    pub version: u32,
    pub reserved: u32,
    pub nvEncOpenEncodeSession:
        Option<unsafe extern "C" fn(*mut c_void, u32, *mut Enc) -> NVENCSTATUS>,
    pub nvEncGetEncodeGUIDCount: Option<unsafe extern "C" fn(Enc, *mut u32) -> NVENCSTATUS>,
    pub nvEncGetEncodeProfileGUIDCount:
        Option<unsafe extern "C" fn(Enc, GUID, *mut u32) -> NVENCSTATUS>,
    pub nvEncGetEncodeProfileGUIDs:
        Option<unsafe extern "C" fn(Enc, GUID, *mut GUID, u32, *mut u32) -> NVENCSTATUS>,
    pub nvEncGetEncodeGUIDs:
        Option<unsafe extern "C" fn(Enc, *mut GUID, u32, *mut u32) -> NVENCSTATUS>,
    pub nvEncGetInputFormatCount: Option<unsafe extern "C" fn(Enc, GUID, *mut u32) -> NVENCSTATUS>,
    pub nvEncGetInputFormats: Option<
        unsafe extern "C" fn(Enc, GUID, *mut NV_ENC_BUFFER_FORMAT, u32, *mut u32) -> NVENCSTATUS,
    >,
    pub nvEncGetEncodeCaps:
        Option<unsafe extern "C" fn(Enc, GUID, *mut NV_ENC_CAPS_PARAM, *mut c_int) -> NVENCSTATUS>,
    pub nvEncGetEncodePresetCount: Option<unsafe extern "C" fn(Enc, GUID, *mut u32) -> NVENCSTATUS>,
    pub nvEncGetEncodePresetGUIDs:
        Option<unsafe extern "C" fn(Enc, GUID, *mut GUID, u32, *mut u32) -> NVENCSTATUS>,
    pub nvEncGetEncodePresetConfig:
        Option<unsafe extern "C" fn(Enc, GUID, GUID, *mut NV_ENC_PRESET_CONFIG) -> NVENCSTATUS>,
    pub nvEncInitializeEncoder:
        Option<unsafe extern "C" fn(Enc, *mut NV_ENC_INITIALIZE_PARAMS) -> NVENCSTATUS>,
    pub nvEncCreateInputBuffer:
        Option<unsafe extern "C" fn(Enc, *mut NV_ENC_CREATE_INPUT_BUFFER) -> NVENCSTATUS>,
    pub nvEncDestroyInputBuffer: Option<unsafe extern "C" fn(Enc, NV_ENC_INPUT_PTR) -> NVENCSTATUS>,
    pub nvEncCreateBitstreamBuffer:
        Option<unsafe extern "C" fn(Enc, *mut NV_ENC_CREATE_BITSTREAM_BUFFER) -> NVENCSTATUS>,
    pub nvEncDestroyBitstreamBuffer:
        Option<unsafe extern "C" fn(Enc, NV_ENC_OUTPUT_PTR) -> NVENCSTATUS>,
    pub nvEncEncodePicture:
        Option<unsafe extern "C" fn(Enc, *mut NV_ENC_PIC_PARAMS) -> NVENCSTATUS>,
    pub nvEncLockBitstream:
        Option<unsafe extern "C" fn(Enc, *mut NV_ENC_LOCK_BITSTREAM) -> NVENCSTATUS>,
    pub nvEncUnlockBitstream: Option<unsafe extern "C" fn(Enc, NV_ENC_OUTPUT_PTR) -> NVENCSTATUS>,
    /// `NV_ENC_LOCK_INPUT_BUFFER *` (not modeled).
    pub nvEncLockInputBuffer: Option<unsafe extern "C" fn(Enc, *mut c_void) -> NVENCSTATUS>,
    pub nvEncUnlockInputBuffer: Option<unsafe extern "C" fn(Enc, NV_ENC_INPUT_PTR) -> NVENCSTATUS>,
    /// `NV_ENC_STAT *` (not modeled).
    pub nvEncGetEncodeStats: Option<unsafe extern "C" fn(Enc, *mut c_void) -> NVENCSTATUS>,
    pub nvEncGetSequenceParams:
        Option<unsafe extern "C" fn(Enc, *mut NV_ENC_SEQUENCE_PARAM_PAYLOAD) -> NVENCSTATUS>,
    /// `NV_ENC_EVENT_PARAMS *` (not modeled).
    pub nvEncRegisterAsyncEvent: Option<unsafe extern "C" fn(Enc, *mut c_void) -> NVENCSTATUS>,
    /// `NV_ENC_EVENT_PARAMS *` (not modeled).
    pub nvEncUnregisterAsyncEvent: Option<unsafe extern "C" fn(Enc, *mut c_void) -> NVENCSTATUS>,
    pub nvEncMapInputResource:
        Option<unsafe extern "C" fn(Enc, *mut NV_ENC_MAP_INPUT_RESOURCE) -> NVENCSTATUS>,
    pub nvEncUnmapInputResource: Option<unsafe extern "C" fn(Enc, NV_ENC_INPUT_PTR) -> NVENCSTATUS>,
    pub nvEncDestroyEncoder: Option<unsafe extern "C" fn(Enc) -> NVENCSTATUS>,
    pub nvEncInvalidateRefFrames: Option<unsafe extern "C" fn(Enc, u64) -> NVENCSTATUS>,
    pub nvEncOpenEncodeSessionEx: Option<
        unsafe extern "C" fn(*mut NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, *mut Enc) -> NVENCSTATUS,
    >,
    pub nvEncRegisterResource:
        Option<unsafe extern "C" fn(Enc, *mut NV_ENC_REGISTER_RESOURCE) -> NVENCSTATUS>,
    pub nvEncUnregisterResource:
        Option<unsafe extern "C" fn(Enc, NV_ENC_REGISTERED_PTR) -> NVENCSTATUS>,
    /// `NV_ENC_RECONFIGURE_PARAMS *` (not modeled).
    pub nvEncReconfigureEncoder: Option<unsafe extern "C" fn(Enc, *mut c_void) -> NVENCSTATUS>,
    pub reserved1: *mut c_void,
    /// `NV_ENC_CREATE_MV_BUFFER *` (not modeled).
    pub nvEncCreateMVBuffer: Option<unsafe extern "C" fn(Enc, *mut c_void) -> NVENCSTATUS>,
    pub nvEncDestroyMVBuffer: Option<unsafe extern "C" fn(Enc, NV_ENC_OUTPUT_PTR) -> NVENCSTATUS>,
    /// `NV_ENC_MEONLY_PARAMS *` (not modeled).
    pub nvEncRunMotionEstimationOnly: Option<unsafe extern "C" fn(Enc, *mut c_void) -> NVENCSTATUS>,
    pub nvEncGetLastErrorString: Option<unsafe extern "C" fn(Enc) -> *const c_char>,
    pub nvEncSetIOCudaStreams:
        Option<unsafe extern "C" fn(Enc, NV_ENC_CUSTREAM_PTR, NV_ENC_CUSTREAM_PTR) -> NVENCSTATUS>,
    pub nvEncGetEncodePresetConfigEx: Option<
        unsafe extern "C" fn(
            Enc,
            GUID,
            GUID,
            NV_ENC_TUNING_INFO,
            *mut NV_ENC_PRESET_CONFIG,
        ) -> NVENCSTATUS,
    >,
    pub nvEncGetSequenceParamEx: Option<
        unsafe extern "C" fn(
            Enc,
            *mut NV_ENC_INITIALIZE_PARAMS,
            *mut NV_ENC_SEQUENCE_PARAM_PAYLOAD,
        ) -> NVENCSTATUS,
    >,
    /// `NV_ENC_RESTORE_ENCODER_STATE_PARAMS *` (not modeled).
    pub nvEncRestoreEncoderState: Option<unsafe extern "C" fn(Enc, *mut c_void) -> NVENCSTATUS>,
    /// `NV_ENC_LOOKAHEAD_PIC_PARAMS *` (not modeled).
    pub nvEncLookaheadPicture: Option<unsafe extern "C" fn(Enc, *mut c_void) -> NVENCSTATUS>,
    pub reserved2: [*mut c_void; 275],
}

zeroed_default!(
    NV_ENC_CAPS_PARAM,
    NV_ENC_CREATE_INPUT_BUFFER,
    NV_ENC_CREATE_BITSTREAM_BUFFER,
    NV_ENC_RC_PARAMS,
    NV_ENC_CONFIG,
    NV_ENC_PRESET_CONFIG,
    NV_ENC_INITIALIZE_PARAMS,
    NV_ENC_PIC_PARAMS,
    NV_ENC_LOCK_BITSTREAM,
    NV_ENC_MAP_INPUT_RESOURCE,
    NV_ENC_REGISTER_RESOURCE,
    NV_ENC_SEQUENCE_PARAM_PAYLOAD,
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS,
    NV_ENCODE_API_FUNCTION_LIST
);

// SAFETY: the table holds only function pointers into the loaded library
// (which stays loaded for the process lifetime) plus null reserved slots.
unsafe impl Send for NV_ENCODE_API_FUNCTION_LIST {}
unsafe impl Sync for NV_ENCODE_API_FUNCTION_LIST {}

impl NVENCSTATUS {
    #[inline]
    pub fn ok(self) -> Result<(), Self> {
        if self == Self::SUCCESS {
            Ok(())
        } else {
            Err(self)
        }
    }
    #[inline]
    pub fn is_ok(self) -> bool {
        self == Self::SUCCESS
    }
}

// ── library ─────────────────────────────────────────────────────────────────

/// The two symbols `nvEncodeAPI` exports.
pub struct NvencFns {
    pub NvEncodeAPIGetMaxSupportedVersion: unsafe extern "C" fn(*mut u32) -> NVENCSTATUS,
    pub NvEncodeAPICreateInstance:
        unsafe extern "C" fn(*mut NV_ENCODE_API_FUNCTION_LIST) -> NVENCSTATUS,
}

fn candidates() -> &'static [&'static str] {
    &[
        "libnvidia-encode.so.1",
        "libnvidia-encode.so",
        "nvEncodeAPI64.dll",
    ]
}

static LIB: OnceLock<Library> = OnceLock::new();
static FNS: LazyLock<Result<NvencFns, LoadError>> = LazyLock::new(|| {
    let lib = try_load(candidates())?;
    let lib = LIB.get_or_init(|| lib);
    unsafe {
        Ok(NvencFns {
            NvEncodeAPIGetMaxSupportedVersion: sym(
                lib,
                "nvEncodeAPI",
                "NvEncodeAPIGetMaxSupportedVersion",
            )?,
            NvEncodeAPICreateInstance: sym(lib, "nvEncodeAPI", "NvEncodeAPICreateInstance")?,
        })
    }
});

#[inline]
pub fn fns() -> Result<&'static NvencFns, &'static LoadError> {
    FNS.as_ref()
}
pub fn is_available() -> bool {
    API.is_ok()
}

/// Why [`api`] could not provide the NVENC function table.
#[derive(Debug, Clone)]
pub enum ApiError {
    /// `nvEncodeAPI` could not be loaded.
    Load(LoadError),
    /// `NvEncodeAPIGetMaxSupportedVersion` or `NvEncodeAPICreateInstance` failed.
    Status {
        call: &'static str,
        status: NVENCSTATUS,
    },
    /// The installed driver supports an older NVENC API than the one bound.
    DriverTooOld {
        /// Driver's maximum `(major, minor)`.
        driver: (u32, u32),
        /// This binding's `(NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION)`.
        bound: (u32, u32),
    },
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(e) => write!(f, "nvEncodeAPI not available: {e}"),
            Self::Status { call, status } => write!(f, "{call} failed: {status:?}"),
            Self::DriverTooOld { driver, bound } => write!(
                f,
                "NVENC API {}.{} is bound but the installed driver supports at most {}.{}; \
                 update the NVIDIA display driver",
                bound.0, bound.1, driver.0, driver.1
            ),
        }
    }
}

impl std::error::Error for ApiError {}

/// The driver's maximum supported NVENC API as `(major, minor)`.
pub fn max_supported_version() -> Result<(u32, u32), ApiError> {
    let f = fns().map_err(|e| ApiError::Load(e.clone()))?;
    let mut v = 0u32;
    let s = unsafe { (f.NvEncodeAPIGetMaxSupportedVersion)(&mut v) };
    s.ok().map_err(|status| ApiError::Status {
        call: "NvEncodeAPIGetMaxSupportedVersion",
        status,
    })?;
    Ok((v >> 4, v & 0xf))
}

static API: LazyLock<Result<NV_ENCODE_API_FUNCTION_LIST, ApiError>> = LazyLock::new(|| {
    let driver = max_supported_version()?;
    let bound = (NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION);
    if driver < bound {
        return Err(ApiError::DriverTooOld { driver, bound });
    }
    let f = fns().map_err(|e| ApiError::Load(e.clone()))?;
    let mut list = NV_ENCODE_API_FUNCTION_LIST {
        version: NV_ENCODE_API_FUNCTION_LIST_VER,
        ..Default::default()
    };
    let s = unsafe { (f.NvEncodeAPICreateInstance)(&mut list) };
    s.ok().map_err(|status| ApiError::Status {
        call: "NvEncodeAPICreateInstance",
        status,
    })?;
    Ok(list)
});

/// The process-wide NVENC function table, created on first use after
/// checking `NvEncodeAPIGetMaxSupportedVersion` against [`NVENCAPI_VERSION`].
pub fn api() -> Result<&'static NV_ENCODE_API_FUNCTION_LIST, &'static ApiError> {
    API.as_ref()
}

/// Layouts and values evaluated from nvEncodeAPI.h 13.1 by clang (identical
/// on `x86_64-pc-windows-msvc` and `x86_64-linux-gnu`).
#[cfg(all(test, target_pointer_width = "64"))]
mod layout_tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of, size_of_val};

    #[test]
    fn enum_values_match_header() {
        assert_eq!(NVENCSTATUS::ERR_NEED_MORE_INPUT.raw(), 17);
        assert_eq!(NVENCSTATUS::ERR_NEED_MORE_OUTPUT.raw(), 26);
        assert_eq!(NV_ENC_BUFFER_FORMAT::NV12.raw(), 0x1);
        assert_eq!(NV_ENC_BUFFER_FORMAT::ARGB.raw(), 0x0100_0000);
        assert_eq!(NV_ENC_BUFFER_FORMAT::P210.raw(), 0x4000_0002);
        assert_eq!(NV_ENC_CAPS::NUM_MAX_BFRAMES.raw(), 0);
        assert_eq!(NV_ENC_CAPS::WIDTH_MAX.raw(), 16);
        assert_eq!(NV_ENC_CAPS::SUPPORT_LOSSLESS_ENCODE.raw(), 34);
        assert_eq!(NV_ENC_CAPS::SUPPORT_10BIT_ENCODE.raw(), 39);
        assert_eq!(NV_ENC_CAPS::NUM_ENCODER_ENGINES.raw(), 49);
        assert_eq!(NV_ENC_CAPS::EXPOSED_COUNT.raw(), 60);
        assert_eq!(NV_ENC_TUNING_INFO::LOW_LATENCY.raw(), 2);
        assert_eq!(NV_ENC_PIC_TYPE::UNKNOWN.raw(), 0xff);
        assert_eq!(NV_ENC_LOOKAHEAD_LEVEL::AUTOSELECT.raw(), 15);
        assert_eq!(NV_ENC_SPLIT_ENCODE_MODE::DISABLE_MODE.raw(), 15);
        assert_eq!(NV_ENC_DEVICE_TYPE::CUDA.raw(), 1);
        assert_eq!(NV_ENC_INPUT_RESOURCE_TYPE::CUDADEVICEPTR.raw(), 1);
        assert_eq!(NV_ENC_BUFFER_USAGE::OUTPUT_RECON.raw(), 4);
    }

    #[test]
    fn guids_match_header() {
        // {6BC82762-4E63-4ca4-AA85-1E50F321F6BF}
        assert_eq!(
            NV_ENC_CODEC_H264_GUID,
            GUID::new(
                0x6bc82762,
                0x4e63,
                0x4ca4,
                [0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf]
            )
        );
        // {790CDC88-4522-4d7b-9425-BDA9975F7603}
        assert_eq!(NV_ENC_CODEC_HEVC_GUID.Data1, 0x790cdc88);
        assert_eq!(NV_ENC_CODEC_HEVC_GUID.Data4[7], 0x03);
        // {0A352289-0AA7-4759-862D-5D15CD16D254}
        assert_eq!(NV_ENC_CODEC_AV1_GUID.Data2, 0x0aa7);
        // {FC0A8D3E-45F8-4CF8-80C7-298871590EBF}
        assert_eq!(
            NV_ENC_PRESET_P1_GUID.Data4,
            [0x80, 0xc7, 0x29, 0x88, 0x71, 0x59, 0x0e, 0xbf]
        );
        // {84848C12-6F71-4C13-931B-53E283F57974}
        assert_eq!(NV_ENC_PRESET_P7_GUID.Data3, 0x4c13);
        // {0727BCAA-78C4-4c83-8C2F-EF3DFF267C6A}
        assert_eq!(NV_ENC_H264_PROFILE_BASELINE_GUID.Data1, 0x0727bcaa);
    }

    #[test]
    fn layout_guid() {
        assert_eq!(size_of::<GUID>(), 16);
        assert_eq!(align_of::<GUID>(), 4);
        let z: GUID = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(GUID, Data1), 0);
        assert_eq!(size_of_val(&z.Data1), 4);
        assert_eq!(offset_of!(GUID, Data2), 4);
        assert_eq!(size_of_val(&z.Data2), 2);
        assert_eq!(offset_of!(GUID, Data3), 6);
        assert_eq!(size_of_val(&z.Data3), 2);
        assert_eq!(offset_of!(GUID, Data4), 8);
        assert_eq!(size_of_val(&z.Data4), 8);
    }

    #[test]
    fn layout_nv_enc_caps_param() {
        assert_eq!(size_of::<NV_ENC_CAPS_PARAM>(), 256);
        assert_eq!(align_of::<NV_ENC_CAPS_PARAM>(), 4);
        let z: NV_ENC_CAPS_PARAM = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_CAPS_PARAM, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_CAPS_PARAM, capsToQuery), 4);
        assert_eq!(size_of_val(&z.capsToQuery), 4);
        assert_eq!(offset_of!(NV_ENC_CAPS_PARAM, reserved), 8);
        assert_eq!(size_of_val(&z.reserved), 248);
    }

    #[test]
    fn layout_nv_enc_create_input_buffer() {
        assert_eq!(size_of::<NV_ENC_CREATE_INPUT_BUFFER>(), 776);
        assert_eq!(align_of::<NV_ENC_CREATE_INPUT_BUFFER>(), 8);
        let z: NV_ENC_CREATE_INPUT_BUFFER = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_CREATE_INPUT_BUFFER, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_CREATE_INPUT_BUFFER, width), 4);
        assert_eq!(size_of_val(&z.width), 4);
        assert_eq!(offset_of!(NV_ENC_CREATE_INPUT_BUFFER, height), 8);
        assert_eq!(size_of_val(&z.height), 4);
        assert_eq!(offset_of!(NV_ENC_CREATE_INPUT_BUFFER, memoryHeap), 12);
        assert_eq!(size_of_val(&z.memoryHeap), 4);
        assert_eq!(offset_of!(NV_ENC_CREATE_INPUT_BUFFER, bufferFmt), 16);
        assert_eq!(size_of_val(&z.bufferFmt), 4);
        assert_eq!(offset_of!(NV_ENC_CREATE_INPUT_BUFFER, reserved), 20);
        assert_eq!(size_of_val(&z.reserved), 4);
        assert_eq!(offset_of!(NV_ENC_CREATE_INPUT_BUFFER, inputBuffer), 24);
        assert_eq!(size_of_val(&z.inputBuffer), 8);
        assert_eq!(offset_of!(NV_ENC_CREATE_INPUT_BUFFER, pSysMemBuffer), 32);
        assert_eq!(size_of_val(&z.pSysMemBuffer), 8);
        assert_eq!(offset_of!(NV_ENC_CREATE_INPUT_BUFFER, reserved1), 40);
        assert_eq!(size_of_val(&z.reserved1), 232);
        assert_eq!(offset_of!(NV_ENC_CREATE_INPUT_BUFFER, reserved2), 272);
        assert_eq!(size_of_val(&z.reserved2), 504);
    }

    #[test]
    fn layout_nv_enc_create_bitstream_buffer() {
        assert_eq!(size_of::<NV_ENC_CREATE_BITSTREAM_BUFFER>(), 776);
        assert_eq!(align_of::<NV_ENC_CREATE_BITSTREAM_BUFFER>(), 8);
        let z: NV_ENC_CREATE_BITSTREAM_BUFFER = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, size), 4);
        assert_eq!(size_of_val(&z.size), 4);
        assert_eq!(offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, memoryHeap), 8);
        assert_eq!(size_of_val(&z.memoryHeap), 4);
        assert_eq!(offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, reserved), 12);
        assert_eq!(size_of_val(&z.reserved), 4);
        assert_eq!(
            offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, bitstreamBuffer),
            16
        );
        assert_eq!(size_of_val(&z.bitstreamBuffer), 8);
        assert_eq!(
            offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, bitstreamBufferPtr),
            24
        );
        assert_eq!(size_of_val(&z.bitstreamBufferPtr), 8);
        assert_eq!(offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, reserved1), 32);
        assert_eq!(size_of_val(&z.reserved1), 232);
        assert_eq!(offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, reserved2), 264);
        assert_eq!(size_of_val(&z.reserved2), 512);
    }

    #[test]
    fn layout_nv_enc_qp() {
        assert_eq!(size_of::<NV_ENC_QP>(), 12);
        assert_eq!(align_of::<NV_ENC_QP>(), 4);
        let z: NV_ENC_QP = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_QP, qpInterP), 0);
        assert_eq!(size_of_val(&z.qpInterP), 4);
        assert_eq!(offset_of!(NV_ENC_QP, qpInterB), 4);
        assert_eq!(size_of_val(&z.qpInterB), 4);
        assert_eq!(offset_of!(NV_ENC_QP, qpIntra), 8);
        assert_eq!(size_of_val(&z.qpIntra), 4);
    }

    #[test]
    fn layout_nv_enc_rc_params() {
        assert_eq!(size_of::<NV_ENC_RC_PARAMS>(), 128);
        assert_eq!(align_of::<NV_ENC_RC_PARAMS>(), 4);
        let z: NV_ENC_RC_PARAMS = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, rateControlMode), 4);
        assert_eq!(size_of_val(&z.rateControlMode), 4);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, constQP), 8);
        assert_eq!(size_of_val(&z.constQP), 12);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, averageBitRate), 20);
        assert_eq!(size_of_val(&z.averageBitRate), 4);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, maxBitRate), 24);
        assert_eq!(size_of_val(&z.maxBitRate), 4);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, vbvBufferSize), 28);
        assert_eq!(size_of_val(&z.vbvBufferSize), 4);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, vbvInitialDelay), 32);
        assert_eq!(size_of_val(&z.vbvInitialDelay), 4);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, minQP), 40);
        assert_eq!(size_of_val(&z.minQP), 12);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, maxQP), 52);
        assert_eq!(size_of_val(&z.maxQP), 12);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, initialRCQP), 64);
        assert_eq!(size_of_val(&z.initialRCQP), 12);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, temporallayerIdxMask), 76);
        assert_eq!(size_of_val(&z.temporallayerIdxMask), 4);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, temporalLayerQP), 80);
        assert_eq!(size_of_val(&z.temporalLayerQP), 8);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, targetQuality), 88);
        assert_eq!(size_of_val(&z.targetQuality), 1);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, targetQualityLSB), 89);
        assert_eq!(size_of_val(&z.targetQualityLSB), 1);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, lookaheadDepth), 90);
        assert_eq!(size_of_val(&z.lookaheadDepth), 2);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, lowDelayKeyFrameScale), 92);
        assert_eq!(size_of_val(&z.lowDelayKeyFrameScale), 1);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, yDcQPIndexOffset), 93);
        assert_eq!(size_of_val(&z.yDcQPIndexOffset), 1);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, uDcQPIndexOffset), 94);
        assert_eq!(size_of_val(&z.uDcQPIndexOffset), 1);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, vDcQPIndexOffset), 95);
        assert_eq!(size_of_val(&z.vDcQPIndexOffset), 1);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, qpMapMode), 96);
        assert_eq!(size_of_val(&z.qpMapMode), 4);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, multiPass), 100);
        assert_eq!(size_of_val(&z.multiPass), 4);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, alphaLayerBitrateRatio), 104);
        assert_eq!(size_of_val(&z.alphaLayerBitrateRatio), 4);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, cbQPIndexOffset), 108);
        assert_eq!(size_of_val(&z.cbQPIndexOffset), 1);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, crQPIndexOffset), 109);
        assert_eq!(size_of_val(&z.crQPIndexOffset), 1);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, reserved2), 110);
        assert_eq!(size_of_val(&z.reserved2), 2);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, lookaheadLevel), 112);
        assert_eq!(size_of_val(&z.lookaheadLevel), 4);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, viewBitrateRatios), 116);
        assert_eq!(size_of_val(&z.viewBitrateRatios), 7);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, reserved3), 123);
        assert_eq!(size_of_val(&z.reserved3), 1);
        assert_eq!(offset_of!(NV_ENC_RC_PARAMS, reserved1), 124);
        assert_eq!(size_of_val(&z.reserved1), 4);
    }

    #[test]
    fn layout_nv_enc_config() {
        assert_eq!(size_of::<NV_ENC_CONFIG>(), 3584);
        assert_eq!(align_of::<NV_ENC_CONFIG>(), 8);
        let z: NV_ENC_CONFIG = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_CONFIG, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_CONFIG, profileGUID), 4);
        assert_eq!(size_of_val(&z.profileGUID), 16);
        assert_eq!(offset_of!(NV_ENC_CONFIG, gopLength), 20);
        assert_eq!(size_of_val(&z.gopLength), 4);
        assert_eq!(offset_of!(NV_ENC_CONFIG, frameIntervalP), 24);
        assert_eq!(size_of_val(&z.frameIntervalP), 4);
        assert_eq!(offset_of!(NV_ENC_CONFIG, monoChromeEncoding), 28);
        assert_eq!(size_of_val(&z.monoChromeEncoding), 4);
        assert_eq!(offset_of!(NV_ENC_CONFIG, frameFieldMode), 32);
        assert_eq!(size_of_val(&z.frameFieldMode), 4);
        assert_eq!(offset_of!(NV_ENC_CONFIG, mvPrecision), 36);
        assert_eq!(size_of_val(&z.mvPrecision), 4);
        assert_eq!(offset_of!(NV_ENC_CONFIG, rcParams), 40);
        assert_eq!(size_of_val(&z.rcParams), 128);
        assert_eq!(offset_of!(NV_ENC_CONFIG, encodeCodecConfig), 168);
        assert_eq!(size_of_val(&z.encodeCodecConfig), 1792);
        assert_eq!(offset_of!(NV_ENC_CONFIG, reserved), 1960);
        assert_eq!(size_of_val(&z.reserved), 1112);
        assert_eq!(offset_of!(NV_ENC_CONFIG, reserved2), 3072);
        assert_eq!(size_of_val(&z.reserved2), 512);
    }

    #[test]
    fn layout_nv_enc_preset_config() {
        assert_eq!(size_of::<NV_ENC_PRESET_CONFIG>(), 5128);
        assert_eq!(align_of::<NV_ENC_PRESET_CONFIG>(), 8);
        let z: NV_ENC_PRESET_CONFIG = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_PRESET_CONFIG, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_PRESET_CONFIG, reserved), 4);
        assert_eq!(size_of_val(&z.reserved), 4);
        assert_eq!(offset_of!(NV_ENC_PRESET_CONFIG, presetCfg), 8);
        assert_eq!(size_of_val(&z.presetCfg), 3584);
        assert_eq!(offset_of!(NV_ENC_PRESET_CONFIG, reserved1), 3592);
        assert_eq!(size_of_val(&z.reserved1), 1024);
        assert_eq!(offset_of!(NV_ENC_PRESET_CONFIG, reserved2), 4616);
        assert_eq!(size_of_val(&z.reserved2), 512);
    }

    #[test]
    fn layout_nvenc_external_me_hint_counts_per_blocktype() {
        assert_eq!(size_of::<NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE>(), 16);
        assert_eq!(align_of::<NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE>(), 4);
        let z: NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE = unsafe { core::mem::zeroed() };
        assert_eq!(
            offset_of!(NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE, reserved1),
            4
        );
        assert_eq!(size_of_val(&z.reserved1), 12);
    }

    #[test]
    fn layout_nv_enc_initialize_params() {
        assert_eq!(size_of::<NV_ENC_INITIALIZE_PARAMS>(), 1800);
        assert_eq!(align_of::<NV_ENC_INITIALIZE_PARAMS>(), 8);
        let z: NV_ENC_INITIALIZE_PARAMS = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, encodeGUID), 4);
        assert_eq!(size_of_val(&z.encodeGUID), 16);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, presetGUID), 20);
        assert_eq!(size_of_val(&z.presetGUID), 16);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, encodeWidth), 36);
        assert_eq!(size_of_val(&z.encodeWidth), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, encodeHeight), 40);
        assert_eq!(size_of_val(&z.encodeHeight), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, darWidth), 44);
        assert_eq!(size_of_val(&z.darWidth), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, darHeight), 48);
        assert_eq!(size_of_val(&z.darHeight), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, frameRateNum), 52);
        assert_eq!(size_of_val(&z.frameRateNum), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, frameRateDen), 56);
        assert_eq!(size_of_val(&z.frameRateDen), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, enableEncodeAsync), 60);
        assert_eq!(size_of_val(&z.enableEncodeAsync), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, enablePTD), 64);
        assert_eq!(size_of_val(&z.enablePTD), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, privDataSize), 72);
        assert_eq!(size_of_val(&z.privDataSize), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, reserved), 76);
        assert_eq!(size_of_val(&z.reserved), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, privData), 80);
        assert_eq!(size_of_val(&z.privData), 8);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, encodeConfig), 88);
        assert_eq!(size_of_val(&z.encodeConfig), 8);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, maxEncodeWidth), 96);
        assert_eq!(size_of_val(&z.maxEncodeWidth), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, maxEncodeHeight), 100);
        assert_eq!(size_of_val(&z.maxEncodeHeight), 4);
        assert_eq!(
            offset_of!(NV_ENC_INITIALIZE_PARAMS, maxMEHintCountsPerBlock),
            104
        );
        assert_eq!(size_of_val(&z.maxMEHintCountsPerBlock), 32);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, tuningInfo), 136);
        assert_eq!(size_of_val(&z.tuningInfo), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, bufferFormat), 140);
        assert_eq!(size_of_val(&z.bufferFormat), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, numStateBuffers), 144);
        assert_eq!(size_of_val(&z.numStateBuffers), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, outputStatsLevel), 148);
        assert_eq!(size_of_val(&z.outputStatsLevel), 4);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, reserved1), 152);
        assert_eq!(size_of_val(&z.reserved1), 1136);
        assert_eq!(offset_of!(NV_ENC_INITIALIZE_PARAMS, reserved2), 1288);
        assert_eq!(size_of_val(&z.reserved2), 512);
    }

    #[test]
    fn layout_nv_enc_pic_params() {
        assert_eq!(size_of::<NV_ENC_PIC_PARAMS>(), 3360);
        assert_eq!(align_of::<NV_ENC_PIC_PARAMS>(), 8);
        let z: NV_ENC_PIC_PARAMS = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, inputWidth), 4);
        assert_eq!(size_of_val(&z.inputWidth), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, inputHeight), 8);
        assert_eq!(size_of_val(&z.inputHeight), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, inputPitch), 12);
        assert_eq!(size_of_val(&z.inputPitch), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, encodePicFlags), 16);
        assert_eq!(size_of_val(&z.encodePicFlags), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, frameIdx), 20);
        assert_eq!(size_of_val(&z.frameIdx), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, inputTimeStamp), 24);
        assert_eq!(size_of_val(&z.inputTimeStamp), 8);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, inputDuration), 32);
        assert_eq!(size_of_val(&z.inputDuration), 8);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, inputBuffer), 40);
        assert_eq!(size_of_val(&z.inputBuffer), 8);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, outputBitstream), 48);
        assert_eq!(size_of_val(&z.outputBitstream), 8);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, completionEvent), 56);
        assert_eq!(size_of_val(&z.completionEvent), 8);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, bufferFmt), 64);
        assert_eq!(size_of_val(&z.bufferFmt), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, pictureStruct), 68);
        assert_eq!(size_of_val(&z.pictureStruct), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, pictureType), 72);
        assert_eq!(size_of_val(&z.pictureType), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, codecPicParams), 80);
        assert_eq!(size_of_val(&z.codecPicParams), 1544);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, meHintCountsPerBlock), 1624);
        assert_eq!(size_of_val(&z.meHintCountsPerBlock), 32);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, meExternalHints), 1656);
        assert_eq!(size_of_val(&z.meExternalHints), 8);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, reserved2), 1664);
        assert_eq!(size_of_val(&z.reserved2), 28);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, reserved5), 1696);
        assert_eq!(size_of_val(&z.reserved5), 16);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, qpDeltaMap), 1712);
        assert_eq!(size_of_val(&z.qpDeltaMap), 8);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, qpDeltaMapSize), 1720);
        assert_eq!(size_of_val(&z.qpDeltaMapSize), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, reservedBitFields), 1724);
        assert_eq!(size_of_val(&z.reservedBitFields), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, meHintRefPicDist), 1728);
        assert_eq!(size_of_val(&z.meHintRefPicDist), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, diffPicNumHint), 1732);
        assert_eq!(size_of_val(&z.diffPicNumHint), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, alphaBuffer), 1736);
        assert_eq!(size_of_val(&z.alphaBuffer), 8);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, meExternalSbHints), 1744);
        assert_eq!(size_of_val(&z.meExternalSbHints), 8);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, meSbHintsCount), 1752);
        assert_eq!(size_of_val(&z.meSbHintsCount), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, stateBufferIdx), 1756);
        assert_eq!(size_of_val(&z.stateBufferIdx), 4);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, outputReconBuffer), 1760);
        assert_eq!(size_of_val(&z.outputReconBuffer), 8);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, reserved3), 1768);
        assert_eq!(size_of_val(&z.reserved3), 1136);
        assert_eq!(offset_of!(NV_ENC_PIC_PARAMS, reserved6), 2904);
        assert_eq!(size_of_val(&z.reserved6), 456);
    }

    #[test]
    fn layout_nv_enc_lock_bitstream() {
        assert_eq!(size_of::<NV_ENC_LOCK_BITSTREAM>(), 1544);
        assert_eq!(align_of::<NV_ENC_LOCK_BITSTREAM>(), 8);
        let z: NV_ENC_LOCK_BITSTREAM = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, outputBitstream), 8);
        assert_eq!(size_of_val(&z.outputBitstream), 8);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, sliceOffsets), 16);
        assert_eq!(size_of_val(&z.sliceOffsets), 8);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, frameIdx), 24);
        assert_eq!(size_of_val(&z.frameIdx), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, hwEncodeStatus), 28);
        assert_eq!(size_of_val(&z.hwEncodeStatus), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, numSlices), 32);
        assert_eq!(size_of_val(&z.numSlices), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, bitstreamSizeInBytes), 36);
        assert_eq!(size_of_val(&z.bitstreamSizeInBytes), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, outputTimeStamp), 40);
        assert_eq!(size_of_val(&z.outputTimeStamp), 8);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, outputDuration), 48);
        assert_eq!(size_of_val(&z.outputDuration), 8);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, bitstreamBufferPtr), 56);
        assert_eq!(size_of_val(&z.bitstreamBufferPtr), 8);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, pictureType), 64);
        assert_eq!(size_of_val(&z.pictureType), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, pictureStruct), 68);
        assert_eq!(size_of_val(&z.pictureStruct), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, frameAvgQP), 72);
        assert_eq!(size_of_val(&z.frameAvgQP), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, frameSatd), 76);
        assert_eq!(size_of_val(&z.frameSatd), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, ltrFrameIdx), 80);
        assert_eq!(size_of_val(&z.ltrFrameIdx), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, ltrFrameBitmap), 84);
        assert_eq!(size_of_val(&z.ltrFrameBitmap), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, temporalId), 88);
        assert_eq!(size_of_val(&z.temporalId), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, intraMBCount), 92);
        assert_eq!(size_of_val(&z.intraMBCount), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, interMBCount), 96);
        assert_eq!(size_of_val(&z.interMBCount), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, averageMVX), 100);
        assert_eq!(size_of_val(&z.averageMVX), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, averageMVY), 104);
        assert_eq!(size_of_val(&z.averageMVY), 4);
        assert_eq!(
            offset_of!(NV_ENC_LOCK_BITSTREAM, alphaLayerSizeInBytes),
            108
        );
        assert_eq!(size_of_val(&z.alphaLayerSizeInBytes), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, outputStatsPtrSize), 112);
        assert_eq!(size_of_val(&z.outputStatsPtrSize), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, reserved), 116);
        assert_eq!(size_of_val(&z.reserved), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, outputStatsPtr), 120);
        assert_eq!(size_of_val(&z.outputStatsPtr), 8);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, frameIdxDisplay), 128);
        assert_eq!(size_of_val(&z.frameIdxDisplay), 4);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, reserved1), 132);
        assert_eq!(size_of_val(&z.reserved1), 876);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, reserved2), 1008);
        assert_eq!(size_of_val(&z.reserved2), 504);
        assert_eq!(offset_of!(NV_ENC_LOCK_BITSTREAM, reservedInternal), 1512);
        assert_eq!(size_of_val(&z.reservedInternal), 32);
    }

    #[test]
    fn layout_nv_enc_map_input_resource() {
        assert_eq!(size_of::<NV_ENC_MAP_INPUT_RESOURCE>(), 1544);
        assert_eq!(align_of::<NV_ENC_MAP_INPUT_RESOURCE>(), 8);
        let z: NV_ENC_MAP_INPUT_RESOURCE = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, subResourceIndex), 4);
        assert_eq!(size_of_val(&z.subResourceIndex), 4);
        assert_eq!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, inputResource), 8);
        assert_eq!(size_of_val(&z.inputResource), 8);
        assert_eq!(
            offset_of!(NV_ENC_MAP_INPUT_RESOURCE, registeredResource),
            16
        );
        assert_eq!(size_of_val(&z.registeredResource), 8);
        assert_eq!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, mappedResource), 24);
        assert_eq!(size_of_val(&z.mappedResource), 8);
        assert_eq!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, mappedBufferFmt), 32);
        assert_eq!(size_of_val(&z.mappedBufferFmt), 4);
        assert_eq!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, reserved1), 36);
        assert_eq!(size_of_val(&z.reserved1), 1004);
        assert_eq!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, reserved2), 1040);
        assert_eq!(size_of_val(&z.reserved2), 504);
    }

    #[test]
    fn layout_nv_enc_register_resource() {
        assert_eq!(size_of::<NV_ENC_REGISTER_RESOURCE>(), 1536);
        assert_eq!(align_of::<NV_ENC_REGISTER_RESOURCE>(), 8);
        let z: NV_ENC_REGISTER_RESOURCE = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, resourceType), 4);
        assert_eq!(size_of_val(&z.resourceType), 4);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, width), 8);
        assert_eq!(size_of_val(&z.width), 4);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, height), 12);
        assert_eq!(size_of_val(&z.height), 4);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, pitch), 16);
        assert_eq!(size_of_val(&z.pitch), 4);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, subResourceIndex), 20);
        assert_eq!(size_of_val(&z.subResourceIndex), 4);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, resourceToRegister), 24);
        assert_eq!(size_of_val(&z.resourceToRegister), 8);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, registeredResource), 32);
        assert_eq!(size_of_val(&z.registeredResource), 8);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, bufferFormat), 40);
        assert_eq!(size_of_val(&z.bufferFormat), 4);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, bufferUsage), 44);
        assert_eq!(size_of_val(&z.bufferUsage), 4);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, pInputFencePoint), 48);
        assert_eq!(size_of_val(&z.pInputFencePoint), 8);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, chromaOffset), 56);
        assert_eq!(size_of_val(&z.chromaOffset), 8);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, chromaOffsetIn), 64);
        assert_eq!(size_of_val(&z.chromaOffsetIn), 8);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, reserved1), 72);
        assert_eq!(size_of_val(&z.reserved1), 976);
        assert_eq!(offset_of!(NV_ENC_REGISTER_RESOURCE, reserved2), 1048);
        assert_eq!(size_of_val(&z.reserved2), 488);
    }

    #[test]
    fn layout_nv_enc_sequence_param_payload() {
        assert_eq!(size_of::<NV_ENC_SEQUENCE_PARAM_PAYLOAD>(), 1544);
        assert_eq!(align_of::<NV_ENC_SEQUENCE_PARAM_PAYLOAD>(), 8);
        let z: NV_ENC_SEQUENCE_PARAM_PAYLOAD = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, inBufferSize), 4);
        assert_eq!(size_of_val(&z.inBufferSize), 4);
        assert_eq!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, spsId), 8);
        assert_eq!(size_of_val(&z.spsId), 4);
        assert_eq!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, ppsId), 12);
        assert_eq!(size_of_val(&z.ppsId), 4);
        assert_eq!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, spsppsBuffer), 16);
        assert_eq!(size_of_val(&z.spsppsBuffer), 8);
        assert_eq!(
            offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, outSPSPPSPayloadSize),
            24
        );
        assert_eq!(size_of_val(&z.outSPSPPSPayloadSize), 8);
        assert_eq!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, reserved), 32);
        assert_eq!(size_of_val(&z.reserved), 1000);
        assert_eq!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, reserved2), 1032);
        assert_eq!(size_of_val(&z.reserved2), 512);
    }

    #[test]
    fn layout_nv_enc_open_encode_session_ex_params() {
        assert_eq!(size_of::<NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS>(), 1552);
        assert_eq!(align_of::<NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS>(), 8);
        let z: NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(
            offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, deviceType),
            4
        );
        assert_eq!(size_of_val(&z.deviceType), 4);
        assert_eq!(offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, device), 8);
        assert_eq!(size_of_val(&z.device), 8);
        assert_eq!(
            offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, reserved),
            16
        );
        assert_eq!(size_of_val(&z.reserved), 8);
        assert_eq!(
            offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, apiVersion),
            24
        );
        assert_eq!(size_of_val(&z.apiVersion), 4);
        assert_eq!(
            offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, reserved1),
            28
        );
        assert_eq!(size_of_val(&z.reserved1), 1012);
        assert_eq!(
            offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, reserved2),
            1040
        );
        assert_eq!(size_of_val(&z.reserved2), 512);
    }

    #[test]
    fn layout_nv_encode_api_function_list() {
        assert_eq!(size_of::<NV_ENCODE_API_FUNCTION_LIST>(), 2552);
        assert_eq!(align_of::<NV_ENCODE_API_FUNCTION_LIST>(), 8);
        let z: NV_ENCODE_API_FUNCTION_LIST = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, version), 0);
        assert_eq!(size_of_val(&z.version), 4);
        assert_eq!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, reserved), 4);
        assert_eq!(size_of_val(&z.reserved), 4);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncOpenEncodeSession),
            8
        );
        assert_eq!(size_of_val(&z.nvEncOpenEncodeSession), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeGUIDCount),
            16
        );
        assert_eq!(size_of_val(&z.nvEncGetEncodeGUIDCount), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeProfileGUIDCount),
            24
        );
        assert_eq!(size_of_val(&z.nvEncGetEncodeProfileGUIDCount), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeProfileGUIDs),
            32
        );
        assert_eq!(size_of_val(&z.nvEncGetEncodeProfileGUIDs), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeGUIDs),
            40
        );
        assert_eq!(size_of_val(&z.nvEncGetEncodeGUIDs), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetInputFormatCount),
            48
        );
        assert_eq!(size_of_val(&z.nvEncGetInputFormatCount), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetInputFormats),
            56
        );
        assert_eq!(size_of_val(&z.nvEncGetInputFormats), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeCaps),
            64
        );
        assert_eq!(size_of_val(&z.nvEncGetEncodeCaps), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodePresetCount),
            72
        );
        assert_eq!(size_of_val(&z.nvEncGetEncodePresetCount), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodePresetGUIDs),
            80
        );
        assert_eq!(size_of_val(&z.nvEncGetEncodePresetGUIDs), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodePresetConfig),
            88
        );
        assert_eq!(size_of_val(&z.nvEncGetEncodePresetConfig), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncInitializeEncoder),
            96
        );
        assert_eq!(size_of_val(&z.nvEncInitializeEncoder), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncCreateInputBuffer),
            104
        );
        assert_eq!(size_of_val(&z.nvEncCreateInputBuffer), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncDestroyInputBuffer),
            112
        );
        assert_eq!(size_of_val(&z.nvEncDestroyInputBuffer), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncCreateBitstreamBuffer),
            120
        );
        assert_eq!(size_of_val(&z.nvEncCreateBitstreamBuffer), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncDestroyBitstreamBuffer),
            128
        );
        assert_eq!(size_of_val(&z.nvEncDestroyBitstreamBuffer), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncEncodePicture),
            136
        );
        assert_eq!(size_of_val(&z.nvEncEncodePicture), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncLockBitstream),
            144
        );
        assert_eq!(size_of_val(&z.nvEncLockBitstream), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncUnlockBitstream),
            152
        );
        assert_eq!(size_of_val(&z.nvEncUnlockBitstream), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncLockInputBuffer),
            160
        );
        assert_eq!(size_of_val(&z.nvEncLockInputBuffer), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncUnlockInputBuffer),
            168
        );
        assert_eq!(size_of_val(&z.nvEncUnlockInputBuffer), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeStats),
            176
        );
        assert_eq!(size_of_val(&z.nvEncGetEncodeStats), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetSequenceParams),
            184
        );
        assert_eq!(size_of_val(&z.nvEncGetSequenceParams), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncRegisterAsyncEvent),
            192
        );
        assert_eq!(size_of_val(&z.nvEncRegisterAsyncEvent), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncUnregisterAsyncEvent),
            200
        );
        assert_eq!(size_of_val(&z.nvEncUnregisterAsyncEvent), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncMapInputResource),
            208
        );
        assert_eq!(size_of_val(&z.nvEncMapInputResource), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncUnmapInputResource),
            216
        );
        assert_eq!(size_of_val(&z.nvEncUnmapInputResource), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncDestroyEncoder),
            224
        );
        assert_eq!(size_of_val(&z.nvEncDestroyEncoder), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncInvalidateRefFrames),
            232
        );
        assert_eq!(size_of_val(&z.nvEncInvalidateRefFrames), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncOpenEncodeSessionEx),
            240
        );
        assert_eq!(size_of_val(&z.nvEncOpenEncodeSessionEx), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncRegisterResource),
            248
        );
        assert_eq!(size_of_val(&z.nvEncRegisterResource), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncUnregisterResource),
            256
        );
        assert_eq!(size_of_val(&z.nvEncUnregisterResource), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncReconfigureEncoder),
            264
        );
        assert_eq!(size_of_val(&z.nvEncReconfigureEncoder), 8);
        assert_eq!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, reserved1), 272);
        assert_eq!(size_of_val(&z.reserved1), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncCreateMVBuffer),
            280
        );
        assert_eq!(size_of_val(&z.nvEncCreateMVBuffer), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncDestroyMVBuffer),
            288
        );
        assert_eq!(size_of_val(&z.nvEncDestroyMVBuffer), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncRunMotionEstimationOnly),
            296
        );
        assert_eq!(size_of_val(&z.nvEncRunMotionEstimationOnly), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetLastErrorString),
            304
        );
        assert_eq!(size_of_val(&z.nvEncGetLastErrorString), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncSetIOCudaStreams),
            312
        );
        assert_eq!(size_of_val(&z.nvEncSetIOCudaStreams), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodePresetConfigEx),
            320
        );
        assert_eq!(size_of_val(&z.nvEncGetEncodePresetConfigEx), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetSequenceParamEx),
            328
        );
        assert_eq!(size_of_val(&z.nvEncGetSequenceParamEx), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncRestoreEncoderState),
            336
        );
        assert_eq!(size_of_val(&z.nvEncRestoreEncoderState), 8);
        assert_eq!(
            offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncLookaheadPicture),
            344
        );
        assert_eq!(size_of_val(&z.nvEncLookaheadPicture), 8);
        assert_eq!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, reserved2), 352);
        assert_eq!(size_of_val(&z.reserved2), 2200);
    }

    #[test]
    fn layout_unions() {
        assert_eq!(size_of::<NV_ENC_CODEC_CONFIG>(), 1792);
        assert_eq!(align_of::<NV_ENC_CODEC_CONFIG>(), 8);
        assert_eq!(size_of::<NV_ENC_CODEC_PIC_PARAMS>(), 1544);
        assert_eq!(align_of::<NV_ENC_CODEC_PIC_PARAMS>(), 8);
    }

    #[test]
    fn struct_versions_match_header() {
        assert_eq!(NVENCAPI_MAJOR_VERSION as u64, 13);
        assert_eq!(NVENCAPI_MINOR_VERSION as u64, 1);
        assert_eq!(NVENCAPI_VERSION as u64, 16777229);
        assert_eq!(crate::nvdec::NVDECAPI_MAJOR_VERSION as u64, 13);
        assert_eq!(crate::nvdec::NVDECAPI_MINOR_VERSION as u64, 1);
        assert_eq!(NVENC_INFINITE_GOPLENGTH as u64, 4294967295);
        assert_eq!(NV_MAX_SEQ_HDR_LEN as u64, 512);
        assert_eq!(NV_ENC_CAPS_PARAM_VER as u64, 1895890957);
        assert_eq!(NV_ENC_CREATE_INPUT_BUFFER_VER as u64, 1895956493);
        assert_eq!(NV_ENC_CREATE_BITSTREAM_BUFFER_VER as u64, 1895890957);
        assert_eq!(NV_ENC_RC_PARAMS_VER as u64, 1895890957);
        assert_eq!(NV_ENC_CONFIG_VER as u64, 4043898893);
        assert_eq!(NV_ENC_INITIALIZE_PARAMS_VER as u64, 4043767821);
        assert_eq!(NV_ENC_PRESET_CONFIG_VER as u64, 4043636749);
        assert_eq!(NV_ENC_PIC_PARAMS_VER as u64, 4043767821);
        assert_eq!(NV_ENC_LOCK_BITSTREAM_VER as u64, 4043440141);
        assert_eq!(NV_ENC_MAP_INPUT_RESOURCE_VER as u64, 1896087565);
        assert_eq!(NV_ENC_REGISTER_RESOURCE_VER as u64, 1896153101);
        assert_eq!(NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER as u64, 1895890957);
        assert_eq!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER as u64, 1895890957);
        assert_eq!(NV_ENCODE_API_FUNCTION_LIST_VER as u64, 1895956493);
    }
}
