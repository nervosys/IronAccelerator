//! NVDEC — safe access to NVIDIA's fixed-function video **decode** engines.
//!
//! Wraps `nvcuvid` ([`iron_cuda_sys::nvdec`]): capability queries
//! ([`DecoderCaps`]), hardware decoder sessions ([`Decoder`]) that decode
//! pictures and map output surfaces to CUDA device pointers ([`MappedFrame`]),
//! context locks ([`CtxLock`]), and a thin wrapper over the library's
//! elementary-stream parser ([`VideoParser`]) — the parser is what turns a
//! bitstream into the [`PicParams`] the decoder consumes.
//!
//! Typical flow (all callbacks run synchronously inside
//! [`VideoParser::parse`]):
//!
//! 1. `sequence` — create a [`Decoder`] sized from the [`VideoFormat`];
//! 2. `decode` — hand each [`PicParams`] to [`Decoder::decode_picture`];
//! 3. `display` — [`Decoder::map_frame`] the picture index and read it.
//!
//! Every call needs a CUDA context: [`DecoderCaps::query_on`], [`Decoder::new`]
//! and the per-call methods bind the device's primary context first.

use crate::drv::Device;
use iron_cuda_sys::driver::{CUdeviceptr, CUresult};
use iron_cuda_sys::nvdec as sys;
use ironaccelerator_core::{BackendKind, Error, Result};
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::sync::{Arc, OnceLock};

pub use sys::{
    cudaVideoChromaFormat as ChromaFormat, cudaVideoCodec as Codec,
    cudaVideoCreateFlags as CreateFlags, cudaVideoDeinterlaceMode as DeinterlaceMode,
    cudaVideoSurfaceFormat as SurfaceFormat, cuvidDecodeStatus as DecodeStatus,
    CUVIDEOFORMAT as VideoFormat, CUVIDPARSERDISPINFO as DisplayInfo, CUVIDPICPARAMS as PicParams,
};

fn fns() -> Result<&'static sys::NvdecFns> {
    static MSG: OnceLock<&'static str> = OnceLock::new();
    sys::fns().map_err(|e| {
        Error::BackendUnavailable(
            MSG.get_or_init(|| Box::leak(format!("nvcuvid: {e}").into_boxed_str())),
        )
    })
}

fn check(_op: &'static str, r: CUresult) -> Result<()> {
    if r.is_ok() {
        Ok(())
    } else {
        Err(Error::Backend {
            backend: BackendKind::Cuda,
            code: r.raw() as i64,
        })
    }
}

fn bind(device: &Device) -> Result<()> {
    device
        .bind()
        .map_err(|_| Error::Other("nvdec: cuCtxSetCurrent failed"))
}

/// Whether `nvcuvid` could be loaded.
pub fn is_available() -> bool {
    sys::is_available()
}

// ════════════════════════════════════════════════════════════════════════════
// Capabilities
// ════════════════════════════════════════════════════════════════════════════

/// Decode capabilities of the NVDEC hardware for one (codec, chroma, bit
/// depth) combination — `cuvidGetDecoderCaps`. When the combination is not
/// supported the driver reports every output field as 0.
#[derive(Copy, Clone, Debug)]
pub struct DecoderCaps {
    /// Codec queried.
    pub codec: Codec,
    /// Chroma format queried.
    pub chroma: ChromaFormat,
    /// Bit depth queried.
    pub bit_depth: u32,
    /// `bIsSupported`.
    pub supported: bool,
    /// `nNumNVDECs` — engines able to decode this combination.
    pub num_engines: u32,
    /// `nOutputFormatMask` — bit *n* set ⇔ [`SurfaceFormat`] value *n* is a
    /// valid output format.
    pub output_format_mask: u16,
    /// `nMaxWidth` — max coded width in pixels.
    pub max_width: u32,
    /// `nMaxHeight` — max coded height in pixels.
    pub max_height: u32,
    /// `nMaxMBCount` — max `coded_width * coded_height / 256`.
    pub max_mb_count: u32,
    /// `nMinWidth` — min coded width in pixels.
    pub min_width: u32,
    /// `nMinHeight` — min coded height in pixels.
    pub min_height: u32,
    /// `bIsHistogramSupported`.
    pub histogram: bool,
    /// `bIsDecodeStatsSupported`.
    pub decode_stats: bool,
}

impl DecoderCaps {
    /// Query capabilities using the CUDA context **current on this thread**.
    /// Use [`query_on`](Self::query_on) to bind a device first.
    pub fn query(codec: Codec, chroma: ChromaFormat, bit_depth: u32) -> Result<Self> {
        if bit_depth < 8 {
            return Err(Error::InvalidArgument("nvdec: bit_depth must be >= 8"));
        }
        let f = fns()?;
        let mut c = sys::CUVIDDECODECAPS {
            eCodecType: codec,
            eChromaFormat: chroma,
            nBitDepthMinus8: bit_depth - 8,
            ..Default::default()
        };
        unsafe { check("cuvidGetDecoderCaps", (f.cuvidGetDecoderCaps)(&mut c))? };
        Ok(Self {
            codec,
            chroma,
            bit_depth,
            supported: c.bIsSupported != 0,
            num_engines: c.nNumNVDECs as u32,
            output_format_mask: c.nOutputFormatMask,
            max_width: c.nMaxWidth,
            max_height: c.nMaxHeight,
            max_mb_count: c.nMaxMBCount,
            min_width: c.nMinWidth as u32,
            min_height: c.nMinHeight as u32,
            histogram: c.bIsHistogramSupported != 0,
            decode_stats: c.bIsDecodeStatsSupported != 0,
        })
    }

    /// Bind `device`'s primary context, then [`query`](Self::query).
    pub fn query_on(
        device: &Device,
        codec: Codec,
        chroma: ChromaFormat,
        bit_depth: u32,
    ) -> Result<Self> {
        bind(device)?;
        Self::query(codec, chroma, bit_depth)
    }

    /// Whether `format` is among the reported output formats.
    pub fn supports_output(&self, format: SurfaceFormat) -> bool {
        format.raw() < 16 && self.output_format_mask & (1 << format.raw()) != 0
    }

    /// Whether a `width × height` stream fits the reported limits.
    pub fn fits(&self, width: u32, height: u32) -> bool {
        self.supported
            && (self.min_width..=self.max_width).contains(&width)
            && (self.min_height..=self.max_height).contains(&height)
            && (width as u64 * height as u64) / 256 <= self.max_mb_count as u64
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Context lock
// ════════════════════════════════════════════════════════════════════════════

/// A `CUvideoctxlock` — mutex-style ownership of a CUDA context shared by
/// several threads (`cuvidCtxLockCreate` / `cuvidCtxLockDestroy`). Pass it in
/// [`DecoderConfig::ctx_lock`] so the decoder takes it around its CUDA calls.
pub struct CtxLock {
    raw: sys::CUvideoctxlock,
    _device: Arc<Device>,
}

unsafe impl Send for CtxLock {}
unsafe impl Sync for CtxLock {}

impl CtxLock {
    /// Create a lock for `device`'s primary context.
    pub fn new(device: Arc<Device>) -> Result<Arc<Self>> {
        let f = fns()?;
        let mut raw = sys::CUvideoctxlock::default();
        unsafe {
            check(
                "cuvidCtxLockCreate",
                (f.cuvidCtxLockCreate)(&mut raw, device.raw_ctx()),
            )?
        };
        Ok(Arc::new(Self {
            raw,
            _device: device,
        }))
    }

    /// Acquire the lock (`cuvidCtxLock`); released when the guard drops.
    pub fn lock(&self) -> Result<CtxLockGuard<'_>> {
        let f = fns()?;
        unsafe { check("cuvidCtxLock", (f.cuvidCtxLock)(self.raw, 0))? };
        Ok(CtxLockGuard { lock: self })
    }

    /// Raw handle.
    pub fn raw(&self) -> sys::CUvideoctxlock {
        self.raw
    }
}

impl Drop for CtxLock {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.cuvidCtxLockDestroy)(self.raw);
            }
        }
    }
}

/// Held [`CtxLock`]; `cuvidCtxUnlock` on drop.
pub struct CtxLockGuard<'a> {
    lock: &'a CtxLock,
}

impl Drop for CtxLockGuard<'_> {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.cuvidCtxUnlock)(self.lock.raw, 0);
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Decoder
// ════════════════════════════════════════════════════════════════════════════

/// Parameters for [`Decoder::new`] (a subset of `CUVIDDECODECREATEINFO`;
/// output is not scaled or cropped).
#[derive(Clone)]
pub struct DecoderConfig {
    /// Codec of the bitstream.
    pub codec: Codec,
    /// Chroma format of the bitstream.
    pub chroma: ChromaFormat,
    /// Bit depth of the bitstream (8, 10, 12).
    pub bit_depth: u32,
    /// Coded width in pixels.
    pub width: u32,
    /// Coded height in pixels.
    pub height: u32,
    /// Internal decode surfaces (DPB). Use at least the parser's
    /// `min_num_decode_surfaces`.
    pub num_decode_surfaces: u32,
    /// Output surfaces that may be mapped at the same time.
    pub num_output_surfaces: u32,
    /// Output surface layout ([`SurfaceFormat::NV12`] for 8-bit 4:2:0).
    pub output_format: SurfaceFormat,
    /// Deinterlacing; [`DeinterlaceMode::Weave`] for progressive content.
    pub deinterlace: DeinterlaceMode,
    /// Decoder path flags (`ulCreationFlags`).
    pub flags: CreateFlags,
    /// Optional context lock the decoder takes around CUDA calls.
    pub ctx_lock: Option<Arc<CtxLock>>,
}

impl DecoderConfig {
    /// 8-bit 4:2:0 NV12-output config for `codec` at `width × height`.
    pub fn new(codec: Codec, width: u32, height: u32) -> Self {
        Self {
            codec,
            chroma: ChromaFormat::_420,
            bit_depth: 8,
            width,
            height,
            num_decode_surfaces: 8,
            num_output_surfaces: 2,
            output_format: SurfaceFormat::NV12,
            deinterlace: DeinterlaceMode::Weave,
            flags: CreateFlags::PreferCUVID,
            ctx_lock: None,
        }
    }

    /// Config matching a parser-reported sequence: coded size, chroma, luma
    /// bit depth, and `min_num_decode_surfaces` (plus headroom).
    pub fn from_format(format: &VideoFormat) -> Self {
        let bit_depth = 8 + format.bit_depth_luma_minus8 as u32;
        Self {
            chroma: format.chroma_format,
            bit_depth,
            num_decode_surfaces: (format.min_num_decode_surfaces as u32).max(1) + 4,
            output_format: if bit_depth > 8 {
                SurfaceFormat::P016
            } else {
                SurfaceFormat::NV12
            },
            ..Self::new(format.codec, format.coded_width, format.coded_height)
        }
    }
}

/// A hardware decoder session (`cuvidCreateDecoder` / `cuvidDestroyDecoder`).
pub struct Decoder {
    raw: sys::CUvideodecoder,
    device: Arc<Device>,
    cfg: DecoderConfig,
}

unsafe impl Send for Decoder {}

impl Decoder {
    /// Create a decoder on `device`'s primary context.
    pub fn new(device: Arc<Device>, cfg: DecoderConfig) -> Result<Self> {
        if cfg.bit_depth < 8 || cfg.width == 0 || cfg.height == 0 {
            return Err(Error::InvalidArgument(
                "nvdec: bit_depth >= 8 and non-zero size required",
            ));
        }
        let f = fns()?;
        bind(&device)?;
        let w = cfg.width as sys::tcu_ulong;
        let h = cfg.height as sys::tcu_ulong;
        let mut ci = sys::CUVIDDECODECREATEINFO {
            ulWidth: w,
            ulHeight: h,
            ulNumDecodeSurfaces: cfg.num_decode_surfaces as sys::tcu_ulong,
            CodecType: cfg.codec,
            ChromaFormat: cfg.chroma,
            ulCreationFlags: cfg.flags.raw() as sys::tcu_ulong,
            bitDepthMinus8: (cfg.bit_depth - 8) as sys::tcu_ulong,
            ulMaxWidth: w,
            ulMaxHeight: h,
            OutputFormat: cfg.output_format,
            DeinterlaceMode: cfg.deinterlace,
            ulTargetWidth: w,
            ulTargetHeight: h,
            ulNumOutputSurfaces: cfg.num_output_surfaces as sys::tcu_ulong,
            vidLock: cfg.ctx_lock.as_ref().map(|l| l.raw()).unwrap_or_default(),
            ..Default::default()
        };
        let mut raw = sys::CUvideodecoder::default();
        unsafe {
            check(
                "cuvidCreateDecoder",
                (f.cuvidCreateDecoder)(&mut raw, &mut ci),
            )?
        };
        Ok(Self { raw, device, cfg })
    }

    /// Configuration this decoder was created with.
    pub fn config(&self) -> &DecoderConfig {
        &self.cfg
    }

    /// Device the decoder runs on.
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// Raw handle.
    pub fn raw(&self) -> sys::CUvideodecoder {
        self.raw
    }

    /// Kick off hardware decode of one picture (`cuvidDecodePicture`).
    ///
    /// # Safety
    /// Every pointer in `pic` (`pBitstreamData`, `pSliceDataOffsets`, and any
    /// inside the codec-specific block) must be valid for the call. Params
    /// handed out by [`VideoParser`]'s `decode` callback satisfy this for the
    /// duration of that callback.
    pub unsafe fn decode_picture(&self, pic: &PicParams) -> Result<()> {
        let f = fns()?;
        bind(&self.device)?;
        let mut p = *pic;
        unsafe {
            check(
                "cuvidDecodePicture",
                (f.cuvidDecodePicture)(self.raw, &mut p),
            )
        }
    }

    /// Decode status of picture `pic_idx` (`cuvidGetDecodeStatus`; Turing+,
    /// H.264/HEVC/JPEG). `Unsupported` if the driver lacks the entry point.
    pub fn decode_status(&self, pic_idx: i32) -> Result<DecodeStatus> {
        let f = fns()?;
        let get = f
            .cuvidGetDecodeStatus
            .ok_or(Error::Unsupported("cuvidGetDecodeStatus"))?;
        bind(&self.device)?;
        let mut st = sys::CUVIDGETDECODESTATUS::default();
        unsafe { check("cuvidGetDecodeStatus", get(self.raw, pic_idx, &mut st))? };
        Ok(st.decodeStatus)
    }

    /// Map decoded picture `info.picture_index` to a CUDA device pointer
    /// (`cuvidMapVideoFrame64`). The surface is unmapped when the returned
    /// [`MappedFrame`] drops; at most `num_output_surfaces` may be mapped.
    pub fn map_frame(&self, info: &DisplayInfo) -> Result<MappedFrame<'_>> {
        let f = fns()?;
        bind(&self.device)?;
        let mut vpp = sys::CUVIDPROCPARAMS {
            progressive_frame: info.progressive_frame,
            top_field_first: info.top_field_first,
            unpaired_field: (info.repeat_first_field < 0) as c_int,
            ..Default::default()
        };
        let mut dptr: u64 = 0;
        let mut pitch: u32 = 0;
        unsafe {
            check(
                "cuvidMapVideoFrame64",
                (f.cuvidMapVideoFrame64)(
                    self.raw,
                    info.picture_index,
                    &mut dptr,
                    &mut pitch,
                    &mut vpp,
                ),
            )?
        };
        Ok(MappedFrame {
            decoder: self,
            dptr,
            pitch,
        })
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            let _ = self.device.bind();
            unsafe {
                let _ = (f.cuvidDestroyDecoder)(self.raw);
            }
        }
    }
}

/// A decoded surface mapped into CUDA address space; unmapped on drop
/// (`cuvidUnmapVideoFrame64`).
///
/// For NV12 / P016 output the luma plane starts at [`device_ptr`](Self::device_ptr)
/// and the interleaved chroma plane at [`chroma_ptr`](Self::chroma_ptr), both
/// with row stride [`pitch`](Self::pitch).
pub struct MappedFrame<'a> {
    decoder: &'a Decoder,
    dptr: u64,
    pitch: u32,
}

impl MappedFrame<'_> {
    /// Device address of the luma plane.
    pub fn device_ptr(&self) -> CUdeviceptr {
        self.dptr
    }
    /// Row pitch in bytes.
    pub fn pitch(&self) -> u32 {
        self.pitch
    }
    /// Output width in pixels.
    pub fn width(&self) -> u32 {
        self.decoder.cfg.width
    }
    /// Output height in pixels.
    pub fn height(&self) -> u32 {
        self.decoder.cfg.height
    }
    /// Device address of the chroma plane of a semi-planar (NV12/P016) surface:
    /// `pitch × height` past the luma plane (height rounded up to even).
    pub fn chroma_ptr(&self) -> CUdeviceptr {
        self.dptr + self.pitch as u64 * ((self.height() as u64 + 1) & !1)
    }

    /// Copy a semi-planar NV12 / P016 surface to host memory, tightly packed:
    /// `height` luma rows, then `ceil(height / 2)` interleaved-chroma rows,
    /// each `width × bytes-per-sample` bytes. Synchronous (`cuMemcpyDtoH`).
    pub fn copy_to_host(&self) -> Result<Vec<u8>> {
        let fmt = self.decoder.cfg.output_format;
        let bps = if fmt == SurfaceFormat::NV12 {
            1
        } else if fmt == SurfaceFormat::P016 {
            2
        } else {
            return Err(Error::Unsupported(
                "MappedFrame::copy_to_host: only NV12 / P016 output",
            ));
        };
        let d =
            iron_cuda_sys::driver::fns().map_err(|_| Error::BackendUnavailable("cuda-driver"))?;
        bind(&self.decoder.device)?;
        let (w, h, pitch) = (
            self.width() as usize * bps,
            self.height() as usize,
            self.pitch as usize,
        );
        let ch = h.div_ceil(2);
        let mut out = Vec::with_capacity(w * (h + ch));
        let mut staging = vec![0u8; pitch * h.max(ch)];
        for (src, rows) in [(self.dptr, h), (self.chroma_ptr(), ch)] {
            unsafe {
                check(
                    "cuMemcpyDtoH",
                    (d.cuMemcpyDtoH_v2)(staging.as_mut_ptr() as *mut c_void, src, pitch * rows),
                )?
            };
            for r in 0..rows {
                out.extend_from_slice(&staging[r * pitch..r * pitch + w]);
            }
        }
        Ok(out)
    }
}

impl Drop for MappedFrame<'_> {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            let _ = self.decoder.device.bind();
            unsafe {
                let _ = (f.cuvidUnmapVideoFrame64)(self.decoder.raw, self.dptr);
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Parser
// ════════════════════════════════════════════════════════════════════════════

/// Callbacks of a [`VideoParser`]. All run synchronously on the thread that
/// calls [`VideoParser::parse`]; a panic inside one is caught and reported to
/// the parser as failure.
pub trait ParserHandler {
    /// New or changed sequence header. Return the number of decode surfaces
    /// to use (`>= 1`, overrides the parser's DPB size when `> 1`), or 0 to
    /// fail.
    fn sequence(&mut self, format: &VideoFormat) -> i32;
    /// A picture is ready to decode (decode order). Return `false` to fail.
    fn decode(&mut self, pic: &PicParams) -> bool;
    /// A picture is ready for display (display order). `None` marks end of
    /// stream (sent after [`VideoParser::flush`]). Return `false` to fail.
    fn display(&mut self, info: Option<&DisplayInfo>) -> bool;
}

/// `cuvidCreateVideoParser` / `cuvidParseVideoData` /
/// `cuvidDestroyVideoParser` around a boxed [`ParserHandler`].
pub struct VideoParser<H: ParserHandler> {
    raw: sys::CUvideoparser,
    handler: Box<H>,
    _not_sync: PhantomData<*mut ()>,
}

unsafe fn handler<'a, H>(user: *mut c_void) -> &'a mut H {
    unsafe { &mut *(user as *mut H) }
}

unsafe extern "C" fn on_sequence<H: ParserHandler>(
    user: *mut c_void,
    fmt: *mut sys::CUVIDEOFORMAT,
) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        handler::<H>(user).sequence(&*fmt)
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn on_decode<H: ParserHandler>(
    user: *mut c_void,
    pic: *mut sys::CUVIDPICPARAMS,
) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        handler::<H>(user).decode(&*pic) as c_int
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn on_display<H: ParserHandler>(
    user: *mut c_void,
    info: *mut sys::CUVIDPARSERDISPINFO,
) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        handler::<H>(user).display(info.as_ref()) as c_int
    }))
    .unwrap_or(0)
}

impl<H: ParserHandler> VideoParser<H> {
    /// Create a parser for `codec`. `max_decode_surfaces` is the parser's
    /// initial DPB size (the `sequence` callback may raise it);
    /// `max_display_delay` 0 gives lowest latency.
    pub fn new(
        codec: Codec,
        max_decode_surfaces: u32,
        max_display_delay: u32,
        handler: H,
    ) -> Result<Self> {
        let f = fns()?;
        let mut handler = Box::new(handler);
        let mut p = sys::CUVIDPARSERPARAMS {
            CodecType: codec,
            ulMaxNumDecodeSurfaces: max_decode_surfaces.max(1),
            ulMaxDisplayDelay: max_display_delay,
            pUserData: &mut *handler as *mut H as *mut c_void,
            pfnSequenceCallback: Some(on_sequence::<H>),
            pfnDecodePicture: Some(on_decode::<H>),
            pfnDisplayPicture: Some(on_display::<H>),
            ..Default::default()
        };
        let mut raw = sys::CUvideoparser::default();
        unsafe {
            check(
                "cuvidCreateVideoParser",
                (f.cuvidCreateVideoParser)(&mut raw, &mut p),
            )?
        };
        Ok(Self {
            raw,
            handler,
            _not_sync: PhantomData,
        })
    }

    /// Feed elementary-stream bytes (`cuvidParseVideoData`). Callbacks fire
    /// before this returns.
    pub fn parse(&mut self, data: &[u8], timestamp: Option<i64>) -> Result<()> {
        let mut flags = 0u32;
        if timestamp.is_some() {
            flags |= sys::CUvideopacketflags::TIMESTAMP.raw();
        }
        self.packet(data, flags, timestamp.unwrap_or(0))
    }

    /// Signal end of stream (`CUVID_PKT_ENDOFSTREAM | CUVID_PKT_NOTIFY_EOS`):
    /// the parser drains queued pictures, then calls `display(None)`.
    pub fn flush(&mut self) -> Result<()> {
        self.packet(
            &[],
            sys::CUvideopacketflags::ENDOFSTREAM.raw() | sys::CUvideopacketflags::NOTIFY_EOS.raw(),
            0,
        )
    }

    fn packet(&mut self, data: &[u8], flags: u32, timestamp: i64) -> Result<()> {
        let f = fns()?;
        let mut pkt = sys::CUVIDSOURCEDATAPACKET {
            flags: flags as sys::tcu_ulong,
            payload_size: data.len() as sys::tcu_ulong,
            payload: if data.is_empty() {
                std::ptr::null()
            } else {
                data.as_ptr()
            },
            timestamp,
        };
        unsafe {
            check(
                "cuvidParseVideoData",
                (f.cuvidParseVideoData)(self.raw, &mut pkt),
            )
        }
    }

    /// The handler.
    pub fn handler(&self) -> &H {
        &self.handler
    }

    /// The handler, mutably.
    pub fn handler_mut(&mut self) -> &mut H {
        &mut self.handler
    }
}

impl<H: ParserHandler> Drop for VideoParser<H> {
    fn drop(&mut self) {
        if let Ok(f) = fns() {
            unsafe {
                let _ = (f.cuvidDestroyVideoParser)(self.raw);
            }
        }
    }
}
