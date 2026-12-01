//! NVDECODE — NVIDIA's fixed-function video decode engines (NVDEC), via the
//! stock `nvcuvid` library (`libnvcuvid.so.1` / `nvcuvid.dll`, shipped with
//! the display driver, not the CUDA toolkit).
//!
//! Bound against `cuviddec.h` / `nvcuvid.h` **13.1** as redistributed in
//! FFmpeg's `nv-codec-headers` (`dynlink_cuviddec.h`, `dynlink_nvcuvid.h`).
//! Every enum value and struct layout below was evaluated from those headers
//! by a C compiler for both `x86_64-pc-windows-msvc` and `x86_64-linux-gnu`;
//! the `layout_tests` module pins the results.
//!
//! **`tcu_ulong` is `unsigned long`**: 32-bit on Windows, 64-bit on Linux.
//! It is mapped to [`c_ulong`], so [`CUVIDDECODECREATEINFO`] (112 vs 176
//! bytes) and [`CUVIDSOURCEDATAPACKET`] (24 vs 32 bytes) differ per OS.
//!
//! Status codes are the driver's [`CUresult`]. C enums that appear as struct
//! fields — read *or* written — are [`ffi_code!`] `u32` newtypes, so a zeroed
//! struct and any value the library writes back are both valid.
//!
//! Codec-specific picture parameters (`CUVIDH264PICPARAMS`, …) are produced
//! by the parser and consumed by the decoder without Rust looking inside, so
//! `CUVIDPICPARAMS::CodecSpecific` is an opaque, correctly-sized-and-aligned
//! blob ([`CUVIDPICPARAMS_CodecSpecific`]).

use crate::driver::{CUcontext, CUresult, CUstream};
use crate::loader::{sym, sym_opt, try_load, LoadError};
use libloading::Library;
use std::ffi::{c_int, c_longlong, c_short, c_uint, c_ulong, c_ulonglong, c_void};
use std::sync::{LazyLock, OnceLock};

/// `NVDECAPI_MAJOR_VERSION` of the header these bindings were evaluated from.
pub const NVDECAPI_MAJOR_VERSION: u32 = 13;
/// `NVDECAPI_MINOR_VERSION` of the header these bindings were evaluated from.
pub const NVDECAPI_MINOR_VERSION: u32 = 1;

/// `tcu_ulong` — `unsigned long` (32-bit on Windows, 64-bit on LP64).
pub type tcu_ulong = c_ulong;
/// `CUvideotimestamp` — `long long`.
pub type CUvideotimestamp = c_longlong;

// ── opaque handles ──────────────────────────────────────────────────────────

/// `CUvideodecoder` (`void *`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug)]
pub struct CUvideodecoder(pub *mut c_void);
/// `CUvideoctxlock` (`struct _CUcontextlock_st *`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug)]
pub struct CUvideoctxlock(pub *mut c_void);
/// `CUvideoparser` (`void *`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug)]
pub struct CUvideoparser(pub *mut c_void);

macro_rules! null_default {
    ($($t:ident),*) => {$(
        impl Default for $t {
            fn default() -> Self {
                Self(std::ptr::null_mut())
            }
        }
        unsafe impl Send for $t {}
        unsafe impl Sync for $t {}
    )*};
}
null_default!(CUvideodecoder, CUvideoctxlock, CUvideoparser);

/// `Default` = all-zero bytes, which the header's "set to zero" reserved
/// fields require and which is a valid value for every field type used here
/// (integers, raw pointers, `Option<fn>`, `u32` newtypes).
macro_rules! zeroed_default {
    ($($t:ident),*) => {$(
        impl Default for $t {
            fn default() -> Self {
                // SAFETY: every field is an integer, raw pointer, Option<fn>
                // or a `u32` newtype, all of which accept the all-zero pattern.
                unsafe { std::mem::zeroed() }
            }
        }
    )*};
}

// ── enums (cuviddec.h / nvcuvid.h) ───────────────────────────────────────────

ffi_code! {
    /// `cudaVideoCodec` (values evaluated from the header by the C compiler).
    pub struct cudaVideoCodec {
        MPEG1 = 0,
        MPEG2 = 1,
        MPEG4 = 2,
        VC1 = 3,
        H264 = 4,
        JPEG = 5,
        H264_SVC = 6,
        H264_MVC = 7,
        HEVC = 8,
        VP8 = 9,
        VP9 = 10,
        AV1 = 11,
        NumCodecs = 12,
        YUV420 = 0x49595556,
        YV12 = 0x59563132,
        NV12 = 0x4E563132,
        YUYV = 0x59555956,
        UYVY = 0x55595659,
    }
}

ffi_code! {
    /// `cudaVideoSurfaceFormat` (values evaluated from the header by the C compiler).
    pub struct cudaVideoSurfaceFormat {
        NV12 = 0,
        P016 = 1,
        YUV444 = 2,
        YUV444_16Bit = 3,
        NV16 = 4,
        P216 = 5,
        NV12_Opaque = 6,
        P016_Opaque = 7,
        YUV444_Opaque = 8,
        YUV444_16Bit_Opaque = 9,
        NV16_Opaque = 10,
        P216_Opaque = 11,
    }
}

ffi_code! {
    /// `cudaVideoDeinterlaceMode` (values evaluated from the header by the C compiler).
    pub struct cudaVideoDeinterlaceMode {
        Weave = 0,
        Bob = 1,
        Adaptive = 2,
    }
}

ffi_code! {
    /// `cudaVideoChromaFormat` (values evaluated from the header by the C compiler).
    /// Enumerators whose C suffix starts with a digit get a leading `_`.
    pub struct cudaVideoChromaFormat {
        Monochrome = 0,
        _420 = 1,
        _422 = 2,
        _444 = 3,
    }
}

ffi_code! {
    /// `cudaVideoCreateFlags` (values evaluated from the header by the C compiler).
    pub struct cudaVideoCreateFlags {
        Default = 0,
        PreferCUDA = 1,
        PreferDXVA = 2,
        PreferCUVID = 4,
    }
}

ffi_code! {
    /// `cuvidDecodeStatus` (values evaluated from the header by the C compiler).
    pub struct cuvidDecodeStatus {
        Invalid = 0,
        InProgress = 1,
        Success = 2,
        Error = 8,
        Error_Concealed = 9,
    }
}

ffi_code! {
    /// `CUvideopacketflags` (values evaluated from the header by the C compiler).
    pub struct CUvideopacketflags {
        ENDOFSTREAM = 1,
        TIMESTAMP = 2,
        DISCONTINUITY = 4,
        ENDOFPICTURE = 8,
        NOTIFY_EOS = 16,
    }
}

// ── cuviddec.h structs ──────────────────────────────────────────────────────

/// `CUVIDDECODECAPS` — in/out struct of `cuvidGetDecoderCaps`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CUVIDDECODECAPS {
    pub eCodecType: cudaVideoCodec,
    pub eChromaFormat: cudaVideoChromaFormat,
    pub nBitDepthMinus8: c_uint,
    pub reserved1: [c_uint; 3],
    pub bIsSupported: u8,
    pub nNumNVDECs: u8,
    pub nOutputFormatMask: u16,
    pub nMaxWidth: c_uint,
    pub nMaxHeight: c_uint,
    pub nMaxMBCount: c_uint,
    pub nMinWidth: u16,
    pub nMinHeight: u16,
    pub bIsHistogramSupported: u8,
    pub nCounterBitDepth: u8,
    pub nMaxHistogramBins: u16,
    pub bIsDecodeStatsSupported: u8,
    pub reserved4: [u8; 3],
    pub reserved3: [c_uint; 9],
}

/// The anonymous `struct { short left, top, right, bottom; }` used for
/// `display_area` / `target_rect` in [`CUVIDDECODECREATEINFO`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CUVIDSHORTRECT {
    pub left: c_short,
    pub top: c_short,
    pub right: c_short,
    pub bottom: c_short,
}

/// `CUVIDDECODECREATEINFO` — argument of `cuvidCreateDecoder`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CUVIDDECODECREATEINFO {
    pub ulWidth: tcu_ulong,
    pub ulHeight: tcu_ulong,
    pub ulNumDecodeSurfaces: tcu_ulong,
    pub CodecType: cudaVideoCodec,
    pub ChromaFormat: cudaVideoChromaFormat,
    pub ulCreationFlags: tcu_ulong,
    pub bitDepthMinus8: tcu_ulong,
    pub ulIntraDecodeOnly: tcu_ulong,
    pub ulMaxWidth: tcu_ulong,
    pub ulMaxHeight: tcu_ulong,
    pub Reserved1: tcu_ulong,
    pub display_area: CUVIDSHORTRECT,
    pub OutputFormat: cudaVideoSurfaceFormat,
    pub DeinterlaceMode: cudaVideoDeinterlaceMode,
    pub ulTargetWidth: tcu_ulong,
    pub ulTargetHeight: tcu_ulong,
    pub ulNumOutputSurfaces: tcu_ulong,
    pub vidLock: CUvideoctxlock,
    pub target_rect: CUVIDSHORTRECT,
    pub enableHistogram: tcu_ulong,
    pub enableDecodeFeatures: tcu_ulong,
    pub Reserved2: [tcu_ulong; 3],
}

/// `CUVIDPICPARAMS::CodecSpecific` — the union of every codec's picture
/// parameters, kept opaque. Its size is `CodecReserved[1024]` (4096 bytes,
/// larger than every codec member) and its alignment is 8 (the H.264 member
/// holds pointers / `unsigned long long`).
#[repr(C, align(8))]
#[derive(Copy, Clone)]
pub struct CUVIDPICPARAMS_CodecSpecific(pub [c_uint; 1024]);

/// `CUVIDPICPARAMS` — picture parameters produced by the parser
/// (`pfnDecodePicture`) and consumed by `cuvidDecodePicture`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUVIDPICPARAMS {
    pub PicWidthInMbs: c_int,
    pub FrameHeightInMbs: c_int,
    pub CurrPicIdx: c_int,
    pub field_pic_flag: c_int,
    pub bottom_field_flag: c_int,
    pub second_field: c_int,
    pub nBitstreamDataLen: c_uint,
    pub pBitstreamData: *const u8,
    pub nNumSlices: c_uint,
    pub pSliceDataOffsets: *const c_uint,
    pub ref_pic_flag: c_int,
    pub intra_pic_flag: c_int,
    pub timestamp: CUvideotimestamp,
    pub Reserved: [c_uint; 28],
    pub CodecSpecific: CUVIDPICPARAMS_CodecSpecific,
}

/// `CUVIDPROCPARAMS` — post-processing parameters of `cuvidMapVideoFrame64`.
/// `pCuvidProcExt` points to a `CUVIDPROCPARAMSEXT`, not bound here (leave null).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CUVIDPROCPARAMS {
    pub progressive_frame: c_int,
    pub second_field: c_int,
    pub top_field_first: c_int,
    pub unpaired_field: c_int,
    pub reserved_flags: c_uint,
    pub reserved_zero: c_uint,
    pub raw_input_dptr: c_ulonglong,
    pub raw_input_pitch: c_uint,
    pub raw_input_format: c_uint,
    pub raw_output_dptr: c_ulonglong,
    pub raw_output_pitch: c_uint,
    pub Reserved1: c_uint,
    pub output_stream: CUstream,
    pub Reserved: [c_uint; 46],
    pub histogram_dptr: *mut c_ulonglong,
    pub pCuvidProcExt: *mut c_void,
}

/// `CUVIDGETDECODESTATUS` — out struct of `cuvidGetDecodeStatus`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CUVIDGETDECODESTATUS {
    pub decodeStatus: cuvidDecodeStatus,
    pub reserved: [c_uint; 31],
    pub pReserved: [*mut c_void; 8],
}

// ── nvcuvid.h structs (parser) ──────────────────────────────────────────────

/// `CUVIDEOFORMAT::frame_rate` (anonymous in the header).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUVIDEOFORMAT_frame_rate {
    pub numerator: c_uint,
    pub denominator: c_uint,
}

/// `CUVIDEOFORMAT::display_area` (anonymous in the header).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUVIDEOFORMAT_display_area {
    pub left: c_int,
    pub top: c_int,
    pub right: c_int,
    pub bottom: c_int,
}

/// `CUVIDEOFORMAT::display_aspect_ratio` (anonymous in the header).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUVIDEOFORMAT_display_aspect_ratio {
    pub x: c_int,
    pub y: c_int,
}

/// `CUVIDEOFORMAT::video_signal_description` (anonymous in the header).
/// `bitfields` packs `video_format:3`, `video_full_range_flag:1`,
/// `reserved_zero_bits:4` (LSB first).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUVIDEOFORMAT_video_signal_description {
    pub bitfields: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
}

/// `CUVIDEOFORMAT` — sequence information passed to `pfnSequenceCallback`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CUVIDEOFORMAT {
    pub codec: cudaVideoCodec,
    pub frame_rate: CUVIDEOFORMAT_frame_rate,
    pub progressive_sequence: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub min_num_decode_surfaces: u8,
    pub coded_width: c_uint,
    pub coded_height: c_uint,
    pub display_area: CUVIDEOFORMAT_display_area,
    pub chroma_format: cudaVideoChromaFormat,
    pub bitrate: c_uint,
    pub display_aspect_ratio: CUVIDEOFORMAT_display_aspect_ratio,
    pub video_signal_description: CUVIDEOFORMAT_video_signal_description,
    pub seqhdr_data_length: c_uint,
}

/// `CUVIDEOFORMATEX` — `CUVIDEOFORMAT` plus the raw sequence header. The
/// header's anonymous union (`CUVIDAV1SEQHDR av1` / `raw_seqhdr_data[1024]`)
/// is exposed as its byte view.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUVIDEOFORMATEX {
    pub format: CUVIDEOFORMAT,
    pub raw_seqhdr_data: [u8; 1024],
}

/// `CUVIDOPERATINGPOINTINFO` — AV1 operating points (`pfnGetOperatingPoint`).
/// The anonymous union is exposed as its `CodecReserved[1024]` byte view.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUVIDOPERATINGPOINTINFO {
    pub codec: cudaVideoCodec,
    pub CodecReserved: [u8; 1024],
}

/// `CUSEIMESSAGE`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUSEIMESSAGE {
    pub sei_message_type: u8,
    pub reserved: [u8; 3],
    pub sei_message_size: c_uint,
}

/// `CUVIDSEIMESSAGEINFO` — SEI messages of one picture (`pfnGetSEIMsg`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CUVIDSEIMESSAGEINFO {
    pub pSEIData: *mut c_void,
    pub pSEIMessage: *mut CUSEIMESSAGE,
    pub sei_message_count: c_uint,
    pub picIdx: c_uint,
}

/// `CUVIDSOURCEDATAPACKET` — one chunk of elementary stream for
/// `cuvidParseVideoData`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CUVIDSOURCEDATAPACKET {
    pub flags: tcu_ulong,
    pub payload_size: tcu_ulong,
    pub payload: *const u8,
    pub timestamp: CUvideotimestamp,
}

/// `CUVIDPARSERDISPINFO` — a picture ready for display (`pfnDisplayPicture`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct CUVIDPARSERDISPINFO {
    pub picture_index: c_int,
    pub progressive_frame: c_int,
    pub top_field_first: c_int,
    pub repeat_first_field: c_int,
    pub timestamp: CUvideotimestamp,
}

/// `PFNVIDSEQUENCECALLBACK`: 0 = fail, 1 = ok, >1 = override parser DPB size.
pub type PFNVIDSEQUENCECALLBACK =
    Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDEOFORMAT) -> c_int>;
/// `PFNVIDDECODECALLBACK`: 0 = fail, >=1 = ok.
pub type PFNVIDDECODECALLBACK =
    Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDPICPARAMS) -> c_int>;
/// `PFNVIDDISPLAYCALLBACK`: 0 = fail, >=1 = ok. A null info pointer marks
/// end of stream when `CUVID_PKT_NOTIFY_EOS` was sent.
pub type PFNVIDDISPLAYCALLBACK =
    Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDPARSERDISPINFO) -> c_int>;
/// `PFNVIDOPPOINTCALLBACK`: <0 = fail, >=0 = operating point (bits 0-9) +
/// output-all-layers (bit 10).
pub type PFNVIDOPPOINTCALLBACK =
    Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDOPERATINGPOINTINFO) -> c_int>;
/// `PFNVIDSEIMSGCALLBACK`: 0 = fail, >=1 = ok.
pub type PFNVIDSEIMSGCALLBACK =
    Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDSEIMESSAGEINFO) -> c_int>;

/// `CUVIDPARSERPARAMS` — argument of `cuvidCreateVideoParser`.
/// `bitfields` packs `bAnnexb:1`, `bMemoryOptimize:1`, `uReserved:30` (LSB first).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CUVIDPARSERPARAMS {
    pub CodecType: cudaVideoCodec,
    pub ulMaxNumDecodeSurfaces: c_uint,
    pub ulClockRate: c_uint,
    pub ulErrorThreshold: c_uint,
    pub ulMaxDisplayDelay: c_uint,
    pub bitfields: c_uint,
    pub uReserved1: [c_uint; 4],
    pub pUserData: *mut c_void,
    pub pfnSequenceCallback: PFNVIDSEQUENCECALLBACK,
    pub pfnDecodePicture: PFNVIDDECODECALLBACK,
    pub pfnDisplayPicture: PFNVIDDISPLAYCALLBACK,
    pub pfnGetOperatingPoint: PFNVIDOPPOINTCALLBACK,
    pub pfnGetSEIMsg: PFNVIDSEIMSGCALLBACK,
    pub pvReserved2: [*mut c_void; 5],
    pub pExtVideoInfo: *mut CUVIDEOFORMATEX,
}

zeroed_default!(
    CUVIDDECODECAPS,
    CUVIDDECODECREATEINFO,
    CUVIDPICPARAMS,
    CUVIDPROCPARAMS,
    CUVIDGETDECODESTATUS,
    CUVIDEOFORMAT,
    CUVIDEOFORMATEX,
    CUVIDOPERATINGPOINTINFO,
    CUVIDSEIMESSAGEINFO,
    CUVIDSOURCEDATAPACKET,
    CUVIDPARSERPARAMS
);

// ── library ─────────────────────────────────────────────────────────────────

/// Function table of `nvcuvid`.
pub struct NvdecFns {
    pub cuvidGetDecoderCaps: unsafe extern "C" fn(*mut CUVIDDECODECAPS) -> CUresult,
    pub cuvidCreateDecoder:
        unsafe extern "C" fn(*mut CUvideodecoder, *mut CUVIDDECODECREATEINFO) -> CUresult,
    pub cuvidDestroyDecoder: unsafe extern "C" fn(CUvideodecoder) -> CUresult,
    pub cuvidDecodePicture: unsafe extern "C" fn(CUvideodecoder, *mut CUVIDPICPARAMS) -> CUresult,
    /// Turing+; HEVC/H.264/JPEG only. Optional so older drivers still load.
    pub cuvidGetDecodeStatus:
        Option<unsafe extern "C" fn(CUvideodecoder, c_int, *mut CUVIDGETDECODESTATUS) -> CUresult>,
    pub cuvidMapVideoFrame64: unsafe extern "C" fn(
        CUvideodecoder,
        c_int,
        *mut c_ulonglong,
        *mut c_uint,
        *mut CUVIDPROCPARAMS,
    ) -> CUresult,
    pub cuvidUnmapVideoFrame64: unsafe extern "C" fn(CUvideodecoder, c_ulonglong) -> CUresult,
    pub cuvidCtxLockCreate: unsafe extern "C" fn(*mut CUvideoctxlock, CUcontext) -> CUresult,
    pub cuvidCtxLockDestroy: unsafe extern "C" fn(CUvideoctxlock) -> CUresult,
    pub cuvidCtxLock: unsafe extern "C" fn(CUvideoctxlock, c_uint) -> CUresult,
    pub cuvidCtxUnlock: unsafe extern "C" fn(CUvideoctxlock, c_uint) -> CUresult,
    pub cuvidCreateVideoParser:
        unsafe extern "C" fn(*mut CUvideoparser, *mut CUVIDPARSERPARAMS) -> CUresult,
    pub cuvidParseVideoData:
        unsafe extern "C" fn(CUvideoparser, *mut CUVIDSOURCEDATAPACKET) -> CUresult,
    pub cuvidDestroyVideoParser: unsafe extern "C" fn(CUvideoparser) -> CUresult,
}

fn candidates() -> &'static [&'static str] {
    &["libnvcuvid.so.1", "libnvcuvid.so", "nvcuvid.dll"]
}

static LIB: OnceLock<Library> = OnceLock::new();
static FNS: LazyLock<Result<NvdecFns, LoadError>> = LazyLock::new(|| {
    let lib = try_load(candidates())?;
    let lib = LIB.get_or_init(|| lib);
    unsafe {
        Ok(NvdecFns {
            cuvidGetDecoderCaps: sym(lib, "nvcuvid", "cuvidGetDecoderCaps")?,
            cuvidCreateDecoder: sym(lib, "nvcuvid", "cuvidCreateDecoder")?,
            cuvidDestroyDecoder: sym(lib, "nvcuvid", "cuvidDestroyDecoder")?,
            cuvidDecodePicture: sym(lib, "nvcuvid", "cuvidDecodePicture")?,
            cuvidGetDecodeStatus: sym_opt(lib, "cuvidGetDecodeStatus"),
            cuvidMapVideoFrame64: sym(lib, "nvcuvid", "cuvidMapVideoFrame64")?,
            cuvidUnmapVideoFrame64: sym(lib, "nvcuvid", "cuvidUnmapVideoFrame64")?,
            cuvidCtxLockCreate: sym(lib, "nvcuvid", "cuvidCtxLockCreate")?,
            cuvidCtxLockDestroy: sym(lib, "nvcuvid", "cuvidCtxLockDestroy")?,
            cuvidCtxLock: sym(lib, "nvcuvid", "cuvidCtxLock")?,
            cuvidCtxUnlock: sym(lib, "nvcuvid", "cuvidCtxUnlock")?,
            cuvidCreateVideoParser: sym(lib, "nvcuvid", "cuvidCreateVideoParser")?,
            cuvidParseVideoData: sym(lib, "nvcuvid", "cuvidParseVideoData")?,
            cuvidDestroyVideoParser: sym(lib, "nvcuvid", "cuvidDestroyVideoParser")?,
        })
    }
});

#[inline]
pub fn fns() -> Result<&'static NvdecFns, &'static LoadError> {
    FNS.as_ref()
}
pub fn is_available() -> bool {
    FNS.is_ok()
}

/// Layout of every struct above, evaluated from the 13.1 headers by clang for
/// `x86_64-pc-windows-msvc` (`cfg(windows)`) and `x86_64-linux-gnu`.
#[cfg(all(test, target_pointer_width = "64"))]
mod layout_tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of, size_of_val};

    #[test]
    fn enum_values_match_header() {
        assert_eq!(cudaVideoCodec::H264.raw(), 4);
        assert_eq!(cudaVideoCodec::HEVC.raw(), 8);
        assert_eq!(cudaVideoCodec::AV1.raw(), 11);
        // (('N'<<24)|('V'<<16)|('1'<<8)|('2'))
        assert_eq!(cudaVideoCodec::NV12.raw(), 0x4E56_3132);
        assert_eq!(cudaVideoSurfaceFormat::P216_Opaque.raw(), 11);
        assert_eq!(cudaVideoChromaFormat::_444.raw(), 3);
        assert_eq!(cudaVideoCreateFlags::PreferCUVID.raw(), 4);
        // 3..=7 are reserved in the header
        assert_eq!(cuvidDecodeStatus::Error.raw(), 8);
        assert_eq!(cuvidDecodeStatus::Error_Concealed.raw(), 9);
        assert_eq!(CUvideopacketflags::NOTIFY_EOS.raw(), 0x10);
    }

    #[test]
    fn layout_cuviddecodecaps() {
        assert_eq!(size_of::<CUVIDDECODECAPS>(), 88);
        assert_eq!(align_of::<CUVIDDECODECAPS>(), 4);
        let z: CUVIDDECODECAPS = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDDECODECAPS, eCodecType), 0);
        assert_eq!(size_of_val(&z.eCodecType), 4);
        assert_eq!(offset_of!(CUVIDDECODECAPS, eChromaFormat), 4);
        assert_eq!(size_of_val(&z.eChromaFormat), 4);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nBitDepthMinus8), 8);
        assert_eq!(size_of_val(&z.nBitDepthMinus8), 4);
        assert_eq!(offset_of!(CUVIDDECODECAPS, reserved1), 12);
        assert_eq!(size_of_val(&z.reserved1), 12);
        assert_eq!(offset_of!(CUVIDDECODECAPS, bIsSupported), 24);
        assert_eq!(size_of_val(&z.bIsSupported), 1);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nNumNVDECs), 25);
        assert_eq!(size_of_val(&z.nNumNVDECs), 1);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nOutputFormatMask), 26);
        assert_eq!(size_of_val(&z.nOutputFormatMask), 2);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nMaxWidth), 28);
        assert_eq!(size_of_val(&z.nMaxWidth), 4);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nMaxHeight), 32);
        assert_eq!(size_of_val(&z.nMaxHeight), 4);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nMaxMBCount), 36);
        assert_eq!(size_of_val(&z.nMaxMBCount), 4);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nMinWidth), 40);
        assert_eq!(size_of_val(&z.nMinWidth), 2);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nMinHeight), 42);
        assert_eq!(size_of_val(&z.nMinHeight), 2);
        assert_eq!(offset_of!(CUVIDDECODECAPS, bIsHistogramSupported), 44);
        assert_eq!(size_of_val(&z.bIsHistogramSupported), 1);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nCounterBitDepth), 45);
        assert_eq!(size_of_val(&z.nCounterBitDepth), 1);
        assert_eq!(offset_of!(CUVIDDECODECAPS, nMaxHistogramBins), 46);
        assert_eq!(size_of_val(&z.nMaxHistogramBins), 2);
        assert_eq!(offset_of!(CUVIDDECODECAPS, bIsDecodeStatsSupported), 48);
        assert_eq!(size_of_val(&z.bIsDecodeStatsSupported), 1);
        assert_eq!(offset_of!(CUVIDDECODECAPS, reserved4), 49);
        assert_eq!(size_of_val(&z.reserved4), 3);
        assert_eq!(offset_of!(CUVIDDECODECAPS, reserved3), 52);
        assert_eq!(size_of_val(&z.reserved3), 36);
    }

    #[test]
    fn layout_cuviddecodecreateinfo() {
        assert_eq!(
            size_of::<CUVIDDECODECREATEINFO>(),
            if cfg!(windows) { 112 } else { 176 }
        );
        assert_eq!(align_of::<CUVIDDECODECREATEINFO>(), 8);
        let z: CUVIDDECODECREATEINFO = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDDECODECREATEINFO, ulWidth), 0);
        assert_eq!(size_of_val(&z.ulWidth), if cfg!(windows) { 4 } else { 8 });
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, ulHeight),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(size_of_val(&z.ulHeight), if cfg!(windows) { 4 } else { 8 });
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, ulNumDecodeSurfaces),
            if cfg!(windows) { 8 } else { 16 }
        );
        assert_eq!(
            size_of_val(&z.ulNumDecodeSurfaces),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, CodecType),
            if cfg!(windows) { 12 } else { 24 }
        );
        assert_eq!(size_of_val(&z.CodecType), 4);
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, ChromaFormat),
            if cfg!(windows) { 16 } else { 28 }
        );
        assert_eq!(size_of_val(&z.ChromaFormat), 4);
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, ulCreationFlags),
            if cfg!(windows) { 20 } else { 32 }
        );
        assert_eq!(
            size_of_val(&z.ulCreationFlags),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, bitDepthMinus8),
            if cfg!(windows) { 24 } else { 40 }
        );
        assert_eq!(
            size_of_val(&z.bitDepthMinus8),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, ulIntraDecodeOnly),
            if cfg!(windows) { 28 } else { 48 }
        );
        assert_eq!(
            size_of_val(&z.ulIntraDecodeOnly),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, ulMaxWidth),
            if cfg!(windows) { 32 } else { 56 }
        );
        assert_eq!(
            size_of_val(&z.ulMaxWidth),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, ulMaxHeight),
            if cfg!(windows) { 36 } else { 64 }
        );
        assert_eq!(
            size_of_val(&z.ulMaxHeight),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, Reserved1),
            if cfg!(windows) { 40 } else { 72 }
        );
        assert_eq!(size_of_val(&z.Reserved1), if cfg!(windows) { 4 } else { 8 });
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, display_area),
            if cfg!(windows) { 44 } else { 80 }
        );
        assert_eq!(size_of_val(&z.display_area), 8);
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, OutputFormat),
            if cfg!(windows) { 52 } else { 88 }
        );
        assert_eq!(size_of_val(&z.OutputFormat), 4);
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, DeinterlaceMode),
            if cfg!(windows) { 56 } else { 92 }
        );
        assert_eq!(size_of_val(&z.DeinterlaceMode), 4);
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, ulTargetWidth),
            if cfg!(windows) { 60 } else { 96 }
        );
        assert_eq!(
            size_of_val(&z.ulTargetWidth),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, ulTargetHeight),
            if cfg!(windows) { 64 } else { 104 }
        );
        assert_eq!(
            size_of_val(&z.ulTargetHeight),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, ulNumOutputSurfaces),
            if cfg!(windows) { 68 } else { 112 }
        );
        assert_eq!(
            size_of_val(&z.ulNumOutputSurfaces),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, vidLock),
            if cfg!(windows) { 72 } else { 120 }
        );
        assert_eq!(size_of_val(&z.vidLock), 8);
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, target_rect),
            if cfg!(windows) { 80 } else { 128 }
        );
        assert_eq!(size_of_val(&z.target_rect), 8);
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, enableHistogram),
            if cfg!(windows) { 88 } else { 136 }
        );
        assert_eq!(
            size_of_val(&z.enableHistogram),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, enableDecodeFeatures),
            if cfg!(windows) { 92 } else { 144 }
        );
        assert_eq!(
            size_of_val(&z.enableDecodeFeatures),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDDECODECREATEINFO, Reserved2),
            if cfg!(windows) { 96 } else { 152 }
        );
        assert_eq!(
            size_of_val(&z.Reserved2),
            if cfg!(windows) { 12 } else { 24 }
        );
    }

    #[test]
    fn layout_cuvidpicparams() {
        assert_eq!(size_of::<CUVIDPICPARAMS>(), 4280);
        assert_eq!(align_of::<CUVIDPICPARAMS>(), 8);
        let z: CUVIDPICPARAMS = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDPICPARAMS, PicWidthInMbs), 0);
        assert_eq!(size_of_val(&z.PicWidthInMbs), 4);
        assert_eq!(offset_of!(CUVIDPICPARAMS, FrameHeightInMbs), 4);
        assert_eq!(size_of_val(&z.FrameHeightInMbs), 4);
        assert_eq!(offset_of!(CUVIDPICPARAMS, CurrPicIdx), 8);
        assert_eq!(size_of_val(&z.CurrPicIdx), 4);
        assert_eq!(offset_of!(CUVIDPICPARAMS, field_pic_flag), 12);
        assert_eq!(size_of_val(&z.field_pic_flag), 4);
        assert_eq!(offset_of!(CUVIDPICPARAMS, bottom_field_flag), 16);
        assert_eq!(size_of_val(&z.bottom_field_flag), 4);
        assert_eq!(offset_of!(CUVIDPICPARAMS, second_field), 20);
        assert_eq!(size_of_val(&z.second_field), 4);
        assert_eq!(offset_of!(CUVIDPICPARAMS, nBitstreamDataLen), 24);
        assert_eq!(size_of_val(&z.nBitstreamDataLen), 4);
        assert_eq!(offset_of!(CUVIDPICPARAMS, pBitstreamData), 32);
        assert_eq!(size_of_val(&z.pBitstreamData), 8);
        assert_eq!(offset_of!(CUVIDPICPARAMS, nNumSlices), 40);
        assert_eq!(size_of_val(&z.nNumSlices), 4);
        assert_eq!(offset_of!(CUVIDPICPARAMS, pSliceDataOffsets), 48);
        assert_eq!(size_of_val(&z.pSliceDataOffsets), 8);
        assert_eq!(offset_of!(CUVIDPICPARAMS, ref_pic_flag), 56);
        assert_eq!(size_of_val(&z.ref_pic_flag), 4);
        assert_eq!(offset_of!(CUVIDPICPARAMS, intra_pic_flag), 60);
        assert_eq!(size_of_val(&z.intra_pic_flag), 4);
        assert_eq!(offset_of!(CUVIDPICPARAMS, timestamp), 64);
        assert_eq!(size_of_val(&z.timestamp), 8);
        assert_eq!(offset_of!(CUVIDPICPARAMS, Reserved), 72);
        assert_eq!(size_of_val(&z.Reserved), 112);
        assert_eq!(offset_of!(CUVIDPICPARAMS, CodecSpecific), 184);
        assert_eq!(size_of_val(&z.CodecSpecific), 4096);
    }

    #[test]
    fn layout_cuvidprocparams() {
        assert_eq!(size_of::<CUVIDPROCPARAMS>(), 264);
        assert_eq!(align_of::<CUVIDPROCPARAMS>(), 8);
        let z: CUVIDPROCPARAMS = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDPROCPARAMS, progressive_frame), 0);
        assert_eq!(size_of_val(&z.progressive_frame), 4);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, second_field), 4);
        assert_eq!(size_of_val(&z.second_field), 4);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, top_field_first), 8);
        assert_eq!(size_of_val(&z.top_field_first), 4);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, unpaired_field), 12);
        assert_eq!(size_of_val(&z.unpaired_field), 4);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, reserved_flags), 16);
        assert_eq!(size_of_val(&z.reserved_flags), 4);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, reserved_zero), 20);
        assert_eq!(size_of_val(&z.reserved_zero), 4);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, raw_input_dptr), 24);
        assert_eq!(size_of_val(&z.raw_input_dptr), 8);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, raw_input_pitch), 32);
        assert_eq!(size_of_val(&z.raw_input_pitch), 4);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, raw_input_format), 36);
        assert_eq!(size_of_val(&z.raw_input_format), 4);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, raw_output_dptr), 40);
        assert_eq!(size_of_val(&z.raw_output_dptr), 8);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, raw_output_pitch), 48);
        assert_eq!(size_of_val(&z.raw_output_pitch), 4);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, Reserved1), 52);
        assert_eq!(size_of_val(&z.Reserved1), 4);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, output_stream), 56);
        assert_eq!(size_of_val(&z.output_stream), 8);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, Reserved), 64);
        assert_eq!(size_of_val(&z.Reserved), 184);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, histogram_dptr), 248);
        assert_eq!(size_of_val(&z.histogram_dptr), 8);
        assert_eq!(offset_of!(CUVIDPROCPARAMS, pCuvidProcExt), 256);
        assert_eq!(size_of_val(&z.pCuvidProcExt), 8);
    }

    #[test]
    fn layout_cuvidgetdecodestatus() {
        assert_eq!(size_of::<CUVIDGETDECODESTATUS>(), 192);
        assert_eq!(align_of::<CUVIDGETDECODESTATUS>(), 8);
        let z: CUVIDGETDECODESTATUS = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDGETDECODESTATUS, decodeStatus), 0);
        assert_eq!(size_of_val(&z.decodeStatus), 4);
        assert_eq!(offset_of!(CUVIDGETDECODESTATUS, reserved), 4);
        assert_eq!(size_of_val(&z.reserved), 124);
        assert_eq!(offset_of!(CUVIDGETDECODESTATUS, pReserved), 128);
        assert_eq!(size_of_val(&z.pReserved), 64);
    }

    #[test]
    fn layout_cuvideoformat() {
        assert_eq!(size_of::<CUVIDEOFORMAT>(), 64);
        assert_eq!(align_of::<CUVIDEOFORMAT>(), 4);
        let z: CUVIDEOFORMAT = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDEOFORMAT, codec), 0);
        assert_eq!(size_of_val(&z.codec), 4);
        assert_eq!(offset_of!(CUVIDEOFORMAT, frame_rate), 4);
        assert_eq!(size_of_val(&z.frame_rate), 8);
        assert_eq!(offset_of!(CUVIDEOFORMAT, progressive_sequence), 12);
        assert_eq!(size_of_val(&z.progressive_sequence), 1);
        assert_eq!(offset_of!(CUVIDEOFORMAT, bit_depth_luma_minus8), 13);
        assert_eq!(size_of_val(&z.bit_depth_luma_minus8), 1);
        assert_eq!(offset_of!(CUVIDEOFORMAT, bit_depth_chroma_minus8), 14);
        assert_eq!(size_of_val(&z.bit_depth_chroma_minus8), 1);
        assert_eq!(offset_of!(CUVIDEOFORMAT, min_num_decode_surfaces), 15);
        assert_eq!(size_of_val(&z.min_num_decode_surfaces), 1);
        assert_eq!(offset_of!(CUVIDEOFORMAT, coded_width), 16);
        assert_eq!(size_of_val(&z.coded_width), 4);
        assert_eq!(offset_of!(CUVIDEOFORMAT, coded_height), 20);
        assert_eq!(size_of_val(&z.coded_height), 4);
        assert_eq!(offset_of!(CUVIDEOFORMAT, display_area), 24);
        assert_eq!(size_of_val(&z.display_area), 16);
        assert_eq!(offset_of!(CUVIDEOFORMAT, chroma_format), 40);
        assert_eq!(size_of_val(&z.chroma_format), 4);
        assert_eq!(offset_of!(CUVIDEOFORMAT, bitrate), 44);
        assert_eq!(size_of_val(&z.bitrate), 4);
        assert_eq!(offset_of!(CUVIDEOFORMAT, display_aspect_ratio), 48);
        assert_eq!(size_of_val(&z.display_aspect_ratio), 8);
        assert_eq!(offset_of!(CUVIDEOFORMAT, video_signal_description), 56);
        assert_eq!(size_of_val(&z.video_signal_description), 4);
        assert_eq!(offset_of!(CUVIDEOFORMAT, seqhdr_data_length), 60);
        assert_eq!(size_of_val(&z.seqhdr_data_length), 4);
    }

    #[test]
    fn layout_cuvideoformatex() {
        assert_eq!(size_of::<CUVIDEOFORMATEX>(), 1088);
        assert_eq!(align_of::<CUVIDEOFORMATEX>(), 4);
        let z: CUVIDEOFORMATEX = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDEOFORMATEX, format), 0);
        assert_eq!(size_of_val(&z.format), 64);
        assert_eq!(offset_of!(CUVIDEOFORMATEX, raw_seqhdr_data), 64);
        assert_eq!(size_of_val(&z.raw_seqhdr_data), 1024);
    }

    #[test]
    fn layout_cuvidoperatingpointinfo() {
        assert_eq!(size_of::<CUVIDOPERATINGPOINTINFO>(), 1028);
        assert_eq!(align_of::<CUVIDOPERATINGPOINTINFO>(), 4);
        let z: CUVIDOPERATINGPOINTINFO = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDOPERATINGPOINTINFO, codec), 0);
        assert_eq!(size_of_val(&z.codec), 4);
        assert_eq!(offset_of!(CUVIDOPERATINGPOINTINFO, CodecReserved), 4);
        assert_eq!(size_of_val(&z.CodecReserved), 1024);
    }

    #[test]
    fn layout_cuseimessage() {
        assert_eq!(size_of::<CUSEIMESSAGE>(), 8);
        assert_eq!(align_of::<CUSEIMESSAGE>(), 4);
        let z: CUSEIMESSAGE = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUSEIMESSAGE, sei_message_type), 0);
        assert_eq!(size_of_val(&z.sei_message_type), 1);
        assert_eq!(offset_of!(CUSEIMESSAGE, reserved), 1);
        assert_eq!(size_of_val(&z.reserved), 3);
        assert_eq!(offset_of!(CUSEIMESSAGE, sei_message_size), 4);
        assert_eq!(size_of_val(&z.sei_message_size), 4);
    }

    #[test]
    fn layout_cuvidseimessageinfo() {
        assert_eq!(size_of::<CUVIDSEIMESSAGEINFO>(), 24);
        assert_eq!(align_of::<CUVIDSEIMESSAGEINFO>(), 8);
        let z: CUVIDSEIMESSAGEINFO = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDSEIMESSAGEINFO, pSEIData), 0);
        assert_eq!(size_of_val(&z.pSEIData), 8);
        assert_eq!(offset_of!(CUVIDSEIMESSAGEINFO, pSEIMessage), 8);
        assert_eq!(size_of_val(&z.pSEIMessage), 8);
        assert_eq!(offset_of!(CUVIDSEIMESSAGEINFO, sei_message_count), 16);
        assert_eq!(size_of_val(&z.sei_message_count), 4);
        assert_eq!(offset_of!(CUVIDSEIMESSAGEINFO, picIdx), 20);
        assert_eq!(size_of_val(&z.picIdx), 4);
    }

    #[test]
    fn layout_cuvidsourcedatapacket() {
        assert_eq!(
            size_of::<CUVIDSOURCEDATAPACKET>(),
            if cfg!(windows) { 24 } else { 32 }
        );
        assert_eq!(align_of::<CUVIDSOURCEDATAPACKET>(), 8);
        let z: CUVIDSOURCEDATAPACKET = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDSOURCEDATAPACKET, flags), 0);
        assert_eq!(size_of_val(&z.flags), if cfg!(windows) { 4 } else { 8 });
        assert_eq!(
            offset_of!(CUVIDSOURCEDATAPACKET, payload_size),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            size_of_val(&z.payload_size),
            if cfg!(windows) { 4 } else { 8 }
        );
        assert_eq!(
            offset_of!(CUVIDSOURCEDATAPACKET, payload),
            if cfg!(windows) { 8 } else { 16 }
        );
        assert_eq!(size_of_val(&z.payload), 8);
        assert_eq!(
            offset_of!(CUVIDSOURCEDATAPACKET, timestamp),
            if cfg!(windows) { 16 } else { 24 }
        );
        assert_eq!(size_of_val(&z.timestamp), 8);
    }

    #[test]
    fn layout_cuvidparserdispinfo() {
        assert_eq!(size_of::<CUVIDPARSERDISPINFO>(), 24);
        assert_eq!(align_of::<CUVIDPARSERDISPINFO>(), 8);
        let z: CUVIDPARSERDISPINFO = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDPARSERDISPINFO, picture_index), 0);
        assert_eq!(size_of_val(&z.picture_index), 4);
        assert_eq!(offset_of!(CUVIDPARSERDISPINFO, progressive_frame), 4);
        assert_eq!(size_of_val(&z.progressive_frame), 4);
        assert_eq!(offset_of!(CUVIDPARSERDISPINFO, top_field_first), 8);
        assert_eq!(size_of_val(&z.top_field_first), 4);
        assert_eq!(offset_of!(CUVIDPARSERDISPINFO, repeat_first_field), 12);
        assert_eq!(size_of_val(&z.repeat_first_field), 4);
        assert_eq!(offset_of!(CUVIDPARSERDISPINFO, timestamp), 16);
        assert_eq!(size_of_val(&z.timestamp), 8);
    }

    #[test]
    fn layout_cuvidparserparams() {
        assert_eq!(size_of::<CUVIDPARSERPARAMS>(), 136);
        assert_eq!(align_of::<CUVIDPARSERPARAMS>(), 8);
        let z: CUVIDPARSERPARAMS = unsafe { core::mem::zeroed() };
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, CodecType), 0);
        assert_eq!(size_of_val(&z.CodecType), 4);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, ulMaxNumDecodeSurfaces), 4);
        assert_eq!(size_of_val(&z.ulMaxNumDecodeSurfaces), 4);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, ulClockRate), 8);
        assert_eq!(size_of_val(&z.ulClockRate), 4);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, ulErrorThreshold), 12);
        assert_eq!(size_of_val(&z.ulErrorThreshold), 4);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, ulMaxDisplayDelay), 16);
        assert_eq!(size_of_val(&z.ulMaxDisplayDelay), 4);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, uReserved1), 24);
        assert_eq!(size_of_val(&z.uReserved1), 16);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pUserData), 40);
        assert_eq!(size_of_val(&z.pUserData), 8);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pfnSequenceCallback), 48);
        assert_eq!(size_of_val(&z.pfnSequenceCallback), 8);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pfnDecodePicture), 56);
        assert_eq!(size_of_val(&z.pfnDecodePicture), 8);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pfnDisplayPicture), 64);
        assert_eq!(size_of_val(&z.pfnDisplayPicture), 8);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pfnGetOperatingPoint), 72);
        assert_eq!(size_of_val(&z.pfnGetOperatingPoint), 8);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pfnGetSEIMsg), 80);
        assert_eq!(size_of_val(&z.pfnGetSEIMsg), 8);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pvReserved2), 88);
        assert_eq!(size_of_val(&z.pvReserved2), 40);
        assert_eq!(offset_of!(CUVIDPARSERPARAMS, pExtVideoInfo), 128);
        assert_eq!(size_of_val(&z.pExtVideoInfo), 8);
    }
}
