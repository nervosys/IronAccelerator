//! NVENC — safe access to NVIDIA's fixed-function video **encode** engines.
//!
//! Wraps `nvEncodeAPI` ([`iron_cuda_sys::nvenc`]). An [`Encoder`] is an
//! encode session opened on a [`Device`]'s primary CUDA context
//! (`nvEncOpenEncodeSessionEx`, device type CUDA). Before initialisation it
//! answers capability questions — supported codecs, profiles, presets, input
//! formats and [`EncoderCaps`]; after [`Encoder::initialize`] it encodes
//! frames that live in CUDA device memory ([`Encoder::encode`]) and returns
//! the bitstream bytes ([`Packet`]).
//!
//! The NVENC function table is created once per process and only after
//! `NvEncodeAPIGetMaxSupportedVersion` confirms the driver supports the bound
//! API ([`api_version`]); an older driver yields
//! [`Error::BackendUnavailable`] naming both versions.
//!
//! Encoding is synchronous (`enableEncodeAsync = 0`) with encoder-side
//! picture-type decision (`enablePTD = 1`).

use crate::drv::Device;
use iron_cuda_sys::driver::CUdeviceptr;
use iron_cuda_sys::nvenc as sys;
use ironaccelerator_core::{BackendKind, Error, Result};
use std::collections::VecDeque;
use std::ffi::{c_int, c_void, CStr};
use std::sync::{Arc, OnceLock};

pub use sys::{
    GUID, NVENCSTATUS as Status, NV_ENC_BUFFER_FORMAT as BufferFormat, NV_ENC_CAPS as Cap,
    NV_ENC_CONFIG as EncodeConfig, NV_ENC_PIC_TYPE as PictureType, NV_ENC_TUNING_INFO as Tuning,
};

type Api = sys::NV_ENCODE_API_FUNCTION_LIST;

fn api() -> Result<&'static Api> {
    static MSG: OnceLock<&'static str> = OnceLock::new();
    sys::api().map_err(|e| {
        Error::BackendUnavailable(
            MSG.get_or_init(|| Box::leak(format!("nvenc: {e}").into_boxed_str())),
        )
    })
}

fn status_error(s: Status) -> Error {
    Error::Backend {
        backend: BackendKind::Cuda,
        code: s.raw() as i64,
    }
}

fn check(_op: &'static str, s: Status) -> Result<()> {
    if s.is_ok() {
        Ok(())
    } else {
        Err(status_error(s))
    }
}

/// Unwrap an optional function-table entry.
fn entry<T>(f: Option<T>, name: &'static str) -> Result<T> {
    f.ok_or(Error::Unsupported(name))
}

/// `(driver max, bound)` NVENC API versions as `(major, minor)` pairs.
pub fn api_version() -> Result<((u32, u32), (u32, u32))> {
    let driver = sys::max_supported_version().map_err(|_| {
        Error::BackendUnavailable("nvenc: NvEncodeAPIGetMaxSupportedVersion unavailable")
    })?;
    Ok((
        driver,
        (sys::NVENCAPI_MAJOR_VERSION, sys::NVENCAPI_MINOR_VERSION),
    ))
}

/// Whether `nvEncodeAPI` loaded and the driver supports the bound API.
pub fn is_available() -> bool {
    sys::is_available()
}

// ════════════════════════════════════════════════════════════════════════════
// Codec / preset identifiers
// ════════════════════════════════════════════════════════════════════════════

/// Codecs NVENC can encode, identified by the header's codec GUIDs.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Codec {
    /// `NV_ENC_CODEC_H264_GUID`.
    H264,
    /// `NV_ENC_CODEC_HEVC_GUID`.
    Hevc,
    /// `NV_ENC_CODEC_AV1_GUID`.
    Av1,
}

impl Codec {
    /// The codec's GUID.
    pub fn guid(self) -> GUID {
        match self {
            Codec::H264 => sys::NV_ENC_CODEC_H264_GUID,
            Codec::Hevc => sys::NV_ENC_CODEC_HEVC_GUID,
            Codec::Av1 => sys::NV_ENC_CODEC_AV1_GUID,
        }
    }

    /// The codec a GUID names, if it is one of the three known codecs.
    pub fn from_guid(g: &GUID) -> Option<Self> {
        [Codec::H264, Codec::Hevc, Codec::Av1]
            .into_iter()
            .find(|c| c.guid() == *g)
    }
}

/// Encoder presets P1 (fastest) … P7 (best quality).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Preset {
    /// `NV_ENC_PRESET_P1_GUID`.
    P1,
    /// `NV_ENC_PRESET_P2_GUID`.
    P2,
    /// `NV_ENC_PRESET_P3_GUID`.
    P3,
    /// `NV_ENC_PRESET_P4_GUID`.
    P4,
    /// `NV_ENC_PRESET_P5_GUID`.
    P5,
    /// `NV_ENC_PRESET_P6_GUID`.
    P6,
    /// `NV_ENC_PRESET_P7_GUID`.
    P7,
}

impl Preset {
    const ALL: [Preset; 7] = [
        Preset::P1,
        Preset::P2,
        Preset::P3,
        Preset::P4,
        Preset::P5,
        Preset::P6,
        Preset::P7,
    ];

    /// The preset's GUID.
    pub fn guid(self) -> GUID {
        match self {
            Preset::P1 => sys::NV_ENC_PRESET_P1_GUID,
            Preset::P2 => sys::NV_ENC_PRESET_P2_GUID,
            Preset::P3 => sys::NV_ENC_PRESET_P3_GUID,
            Preset::P4 => sys::NV_ENC_PRESET_P4_GUID,
            Preset::P5 => sys::NV_ENC_PRESET_P5_GUID,
            Preset::P6 => sys::NV_ENC_PRESET_P6_GUID,
            Preset::P7 => sys::NV_ENC_PRESET_P7_GUID,
        }
    }

    /// The preset a GUID names, if it is P1…P7.
    pub fn from_guid(g: &GUID) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.guid() == *g)
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Capabilities
// ════════════════════════════════════════════════════════════════════════════

/// Common `nvEncGetEncodeCaps` answers for one codec. Query any other
/// [`Cap`] with [`Encoder::cap`].
///
/// NVENC does not report a maximum concurrent-session count; the closest
/// hardware figure is [`num_engines`](Self::num_engines).
#[derive(Copy, Clone, Debug, Default)]
pub struct EncoderCaps {
    /// `NV_ENC_CAPS_WIDTH_MAX`.
    pub max_width: i32,
    /// `NV_ENC_CAPS_HEIGHT_MAX`.
    pub max_height: i32,
    /// `NV_ENC_CAPS_WIDTH_MIN`.
    pub min_width: i32,
    /// `NV_ENC_CAPS_HEIGHT_MIN`.
    pub min_height: i32,
    /// `NV_ENC_CAPS_NUM_MAX_BFRAMES`.
    pub max_b_frames: i32,
    /// `NV_ENC_CAPS_SUPPORT_LOSSLESS_ENCODE`.
    pub lossless: bool,
    /// `NV_ENC_CAPS_SUPPORT_10BIT_ENCODE`.
    pub ten_bit: bool,
    /// `NV_ENC_CAPS_SUPPORT_YUV444_ENCODE`.
    pub yuv444: bool,
    /// `NV_ENC_CAPS_SUPPORT_LOOKAHEAD`.
    pub lookahead: bool,
    /// `NV_ENC_CAPS_ASYNC_ENCODE_SUPPORT`.
    pub async_encode: bool,
    /// `NV_ENC_CAPS_MB_PER_SEC_MAX`.
    pub max_mb_per_sec: i32,
    /// `NV_ENC_CAPS_NUM_ENCODER_ENGINES`.
    pub num_engines: i32,
    /// `NV_ENC_CAPS_SUPPORTED_RATECONTROL_MODES` (bitmask).
    pub rate_control_modes: i32,
}

// ════════════════════════════════════════════════════════════════════════════
// Encoder
// ════════════════════════════════════════════════════════════════════════════

/// Session parameters for [`Encoder::initialize`].
#[derive(Copy, Clone, Debug)]
pub struct EncodeParams {
    /// Codec.
    pub codec: Codec,
    /// Preset.
    pub preset: Preset,
    /// Tuning applied to the preset (`nvEncGetEncodePresetConfigEx`).
    pub tuning: Tuning,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Input surface format (e.g. [`BufferFormat::NV12`], [`BufferFormat::ARGB`]).
    pub format: BufferFormat,
    /// Frame rate as `(numerator, denominator)`.
    pub frame_rate: (u32, u32),
    /// GOP length override (`None` keeps the preset's value).
    pub gop_length: Option<u32>,
    /// `frameIntervalP` override: 1 = IPP…, 2 = IBP… (`None` keeps the preset's).
    pub frame_interval_p: Option<i32>,
    /// Output bitstream buffers; must exceed the number of frames the
    /// encoder may hold back (B-frames + lookahead).
    pub bitstream_buffers: u32,
}

impl EncodeParams {
    /// Low-latency, 30 fps defaults for `codec` at `width × height` in `format`.
    pub fn new(codec: Codec, width: u32, height: u32, format: BufferFormat) -> Self {
        Self {
            codec,
            preset: Preset::P4,
            tuning: Tuning::LOW_LATENCY,
            width,
            height,
            format,
            frame_rate: (30, 1),
            gop_length: None,
            frame_interval_p: None,
            bitstream_buffers: 8,
        }
    }
}

/// One encoded access unit.
#[derive(Clone, Debug)]
pub struct Packet {
    /// Bitstream bytes (Annex-B for H.264/HEVC, OBUs for AV1).
    pub data: Vec<u8>,
    /// Picture type the encoder chose.
    pub picture_type: PictureType,
    /// `inputTimeStamp` of the frame this packet encodes.
    pub timestamp: u64,
    /// `frameIdx` of the frame this packet encodes.
    pub frame_idx: u32,
}

struct Registration {
    ptr: CUdeviceptr,
    pitch: u32,
    handle: sys::NV_ENC_REGISTERED_PTR,
}

struct Pending {
    bitstream: usize,
    mapped: sys::NV_ENC_INPUT_PTR,
}

struct Session {
    params: EncodeParams,
    bitstreams: Vec<sys::NV_ENC_OUTPUT_PTR>,
    next: usize,
    pending: VecDeque<Pending>,
    registered: Vec<Registration>,
    frame_idx: u32,
}

/// An NVENC encode session on one CUDA device.
pub struct Encoder {
    api: &'static Api,
    raw: *mut c_void,
    device: Arc<Device>,
    session: Option<Session>,
}

unsafe impl Send for Encoder {}

impl Encoder {
    /// Open an encode session on `device`'s primary context
    /// (`nvEncOpenEncodeSessionEx`, `NV_ENC_DEVICE_TYPE_CUDA`).
    pub fn open(device: Arc<Device>) -> Result<Self> {
        let api = api()?;
        let open = entry(api.nvEncOpenEncodeSessionEx, "nvEncOpenEncodeSessionEx")?;
        device
            .bind()
            .map_err(|_| Error::Other("nvenc: cuCtxSetCurrent failed"))?;
        let mut p = sys::NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS {
            version: sys::NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER,
            deviceType: sys::NV_ENC_DEVICE_TYPE::CUDA,
            device: device.raw_ctx().0,
            apiVersion: sys::NVENCAPI_VERSION,
            ..Default::default()
        };
        let mut raw: *mut c_void = std::ptr::null_mut();
        let s = unsafe { open(&mut p, &mut raw) };
        if !s.is_ok() {
            // The header requires destroying a session handle even when open
            // failed, if one was returned.
            if !raw.is_null() {
                if let Some(d) = api.nvEncDestroyEncoder {
                    unsafe {
                        let _ = d(raw);
                    }
                }
            }
            check("nvEncOpenEncodeSessionEx", s)?;
        }
        Ok(Self {
            api,
            raw,
            device,
            session: None,
        })
    }

    /// Device the session runs on.
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// The driver's description of the last error on this session
    /// (`nvEncGetLastErrorString`).
    pub fn last_error(&self) -> Option<String> {
        let f = self.api.nvEncGetLastErrorString?;
        let p = unsafe { f(self.raw) };
        if p.is_null() {
            return None;
        }
        let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
        (!s.is_empty()).then_some(s)
    }

    /// Encode GUIDs the hardware supports (`nvEncGetEncodeGUIDs`).
    pub fn codec_guids(&self) -> Result<Vec<GUID>> {
        let count = entry(self.api.nvEncGetEncodeGUIDCount, "nvEncGetEncodeGUIDCount")?;
        let get = entry(self.api.nvEncGetEncodeGUIDs, "nvEncGetEncodeGUIDs")?;
        let mut n = 0u32;
        unsafe { check("nvEncGetEncodeGUIDCount", count(self.raw, &mut n))? };
        let mut v = vec![GUID::default(); n as usize];
        let mut got = 0u32;
        unsafe {
            check(
                "nvEncGetEncodeGUIDs",
                get(self.raw, v.as_mut_ptr(), n, &mut got),
            )?
        };
        v.truncate(got as usize);
        Ok(v)
    }

    /// Supported codecs among [`Codec`] (unknown GUIDs are skipped).
    pub fn codecs(&self) -> Result<Vec<Codec>> {
        Ok(self
            .codec_guids()?
            .iter()
            .filter_map(Codec::from_guid)
            .collect())
    }

    /// Profile GUIDs supported for `codec` (`nvEncGetEncodeProfileGUIDs`).
    pub fn profile_guids(&self, codec: Codec) -> Result<Vec<GUID>> {
        let count = entry(
            self.api.nvEncGetEncodeProfileGUIDCount,
            "nvEncGetEncodeProfileGUIDCount",
        )?;
        let get = entry(
            self.api.nvEncGetEncodeProfileGUIDs,
            "nvEncGetEncodeProfileGUIDs",
        )?;
        let mut n = 0u32;
        unsafe {
            check(
                "nvEncGetEncodeProfileGUIDCount",
                count(self.raw, codec.guid(), &mut n),
            )?
        };
        let mut v = vec![GUID::default(); n as usize];
        let mut got = 0u32;
        unsafe {
            check(
                "nvEncGetEncodeProfileGUIDs",
                get(self.raw, codec.guid(), v.as_mut_ptr(), n, &mut got),
            )?
        };
        v.truncate(got as usize);
        Ok(v)
    }

    /// Presets supported for `codec` (`nvEncGetEncodePresetGUIDs`).
    pub fn presets(&self, codec: Codec) -> Result<Vec<Preset>> {
        let count = entry(
            self.api.nvEncGetEncodePresetCount,
            "nvEncGetEncodePresetCount",
        )?;
        let get = entry(
            self.api.nvEncGetEncodePresetGUIDs,
            "nvEncGetEncodePresetGUIDs",
        )?;
        let mut n = 0u32;
        unsafe {
            check(
                "nvEncGetEncodePresetCount",
                count(self.raw, codec.guid(), &mut n),
            )?
        };
        let mut v = vec![GUID::default(); n as usize];
        let mut got = 0u32;
        unsafe {
            check(
                "nvEncGetEncodePresetGUIDs",
                get(self.raw, codec.guid(), v.as_mut_ptr(), n, &mut got),
            )?
        };
        v.truncate(got as usize);
        Ok(v.iter().filter_map(Preset::from_guid).collect())
    }

    /// Input surface formats accepted for `codec` (`nvEncGetInputFormats`).
    pub fn input_formats(&self, codec: Codec) -> Result<Vec<BufferFormat>> {
        let count = entry(
            self.api.nvEncGetInputFormatCount,
            "nvEncGetInputFormatCount",
        )?;
        let get = entry(self.api.nvEncGetInputFormats, "nvEncGetInputFormats")?;
        let mut n = 0u32;
        unsafe {
            check(
                "nvEncGetInputFormatCount",
                count(self.raw, codec.guid(), &mut n),
            )?
        };
        let mut v = vec![BufferFormat::UNDEFINED; n as usize];
        let mut got = 0u32;
        unsafe {
            check(
                "nvEncGetInputFormats",
                get(self.raw, codec.guid(), v.as_mut_ptr(), n, &mut got),
            )?
        };
        v.truncate(got as usize);
        Ok(v)
    }

    /// One capability value for `codec` (`nvEncGetEncodeCaps`).
    pub fn cap(&self, codec: Codec, cap: Cap) -> Result<i32> {
        let get = entry(self.api.nvEncGetEncodeCaps, "nvEncGetEncodeCaps")?;
        let mut p = sys::NV_ENC_CAPS_PARAM {
            version: sys::NV_ENC_CAPS_PARAM_VER,
            capsToQuery: cap,
            ..Default::default()
        };
        let mut v: c_int = 0;
        unsafe {
            check(
                "nvEncGetEncodeCaps",
                get(self.raw, codec.guid(), &mut p, &mut v),
            )?
        };
        Ok(v)
    }

    /// The common capabilities of `codec`.
    pub fn caps(&self, codec: Codec) -> Result<EncoderCaps> {
        let c = |cap| self.cap(codec, cap);
        Ok(EncoderCaps {
            max_width: c(Cap::WIDTH_MAX)?,
            max_height: c(Cap::HEIGHT_MAX)?,
            min_width: c(Cap::WIDTH_MIN)?,
            min_height: c(Cap::HEIGHT_MIN)?,
            max_b_frames: c(Cap::NUM_MAX_BFRAMES)?,
            lossless: c(Cap::SUPPORT_LOSSLESS_ENCODE)? != 0,
            ten_bit: c(Cap::SUPPORT_10BIT_ENCODE)? != 0,
            yuv444: c(Cap::SUPPORT_YUV444_ENCODE)? != 0,
            lookahead: c(Cap::SUPPORT_LOOKAHEAD)? != 0,
            async_encode: c(Cap::ASYNC_ENCODE_SUPPORT)? != 0,
            max_mb_per_sec: c(Cap::MB_PER_SEC_MAX)?,
            num_engines: c(Cap::NUM_ENCODER_ENGINES)?,
            rate_control_modes: c(Cap::SUPPORTED_RATECONTROL_MODES)?,
        })
    }

    /// The configuration `preset` + `tuning` expands to for `codec`
    /// (`nvEncGetEncodePresetConfigEx`). Adjust it and pass it to
    /// [`initialize_with_config`](Self::initialize_with_config).
    pub fn preset_config(
        &self,
        codec: Codec,
        preset: Preset,
        tuning: Tuning,
    ) -> Result<Box<EncodeConfig>> {
        let get = entry(
            self.api.nvEncGetEncodePresetConfigEx,
            "nvEncGetEncodePresetConfigEx",
        )?;
        let mut pc: Box<sys::NV_ENC_PRESET_CONFIG> = Box::default();
        pc.version = sys::NV_ENC_PRESET_CONFIG_VER;
        pc.presetCfg.version = sys::NV_ENC_CONFIG_VER;
        unsafe {
            check(
                "nvEncGetEncodePresetConfigEx",
                get(self.raw, codec.guid(), preset.guid(), tuning, &mut *pc),
            )?
        };
        Ok(Box::new(pc.presetCfg))
    }

    /// Initialise the session from the preset named in `params`
    /// (`nvEncInitializeEncoder`) and allocate its bitstream buffers.
    pub fn initialize(&mut self, params: EncodeParams) -> Result<()> {
        let mut cfg = self.preset_config(params.codec, params.preset, params.tuning)?;
        if let Some(g) = params.gop_length {
            cfg.gopLength = g;
        }
        if let Some(p) = params.frame_interval_p {
            cfg.frameIntervalP = p;
        }
        self.initialize_with_config(params, *cfg)
    }

    /// Initialise the session with an explicit configuration (normally a
    /// [`preset_config`](Self::preset_config) result, possibly modified).
    pub fn initialize_with_config(
        &mut self,
        params: EncodeParams,
        mut config: EncodeConfig,
    ) -> Result<()> {
        if self.session.is_some() {
            return Err(Error::InvalidArgument("nvenc: session already initialised"));
        }
        if params.width == 0 || params.height == 0 || params.bitstream_buffers == 0 {
            return Err(Error::InvalidArgument(
                "nvenc: non-zero size and bitstream_buffers required",
            ));
        }
        let init = entry(self.api.nvEncInitializeEncoder, "nvEncInitializeEncoder")?;
        let create_bs = entry(
            self.api.nvEncCreateBitstreamBuffer,
            "nvEncCreateBitstreamBuffer",
        )?;
        self.bind()?;
        config.version = sys::NV_ENC_CONFIG_VER;
        let mut ip: Box<sys::NV_ENC_INITIALIZE_PARAMS> = Box::default();
        ip.version = sys::NV_ENC_INITIALIZE_PARAMS_VER;
        ip.encodeGUID = params.codec.guid();
        ip.presetGUID = params.preset.guid();
        ip.encodeWidth = params.width;
        ip.encodeHeight = params.height;
        ip.darWidth = params.width;
        ip.darHeight = params.height;
        ip.frameRateNum = params.frame_rate.0;
        ip.frameRateDen = params.frame_rate.1.max(1);
        ip.enableEncodeAsync = 0;
        ip.enablePTD = 1;
        ip.encodeConfig = &mut config;
        ip.maxEncodeWidth = params.width;
        ip.maxEncodeHeight = params.height;
        ip.tuningInfo = params.tuning;
        ip.bufferFormat = params.format;
        unsafe { check("nvEncInitializeEncoder", init(self.raw, &mut *ip))? };

        let mut session = Session {
            params,
            bitstreams: Vec::with_capacity(params.bitstream_buffers as usize),
            next: 0,
            pending: VecDeque::new(),
            registered: Vec::new(),
            frame_idx: 0,
        };
        for _ in 0..params.bitstream_buffers {
            let mut b = sys::NV_ENC_CREATE_BITSTREAM_BUFFER {
                version: sys::NV_ENC_CREATE_BITSTREAM_BUFFER_VER,
                ..Default::default()
            };
            let s = unsafe { create_bs(self.raw, &mut b) };
            if !s.is_ok() {
                self.session = Some(session); // let Drop free what was created
                return check("nvEncCreateBitstreamBuffer", s);
            }
            session.bitstreams.push(b.bitstreamBuffer);
        }
        self.session = Some(session);
        Ok(())
    }

    /// Codec headers (SPS/PPS for H.264, VPS/SPS/PPS for HEVC, sequence header
    /// OBU for AV1) of the initialised session (`nvEncGetSequenceParams`).
    pub fn sequence_params(&self) -> Result<Vec<u8>> {
        if self.session.is_none() {
            return Err(Error::InvalidArgument("nvenc: session not initialised"));
        }
        let get = entry(self.api.nvEncGetSequenceParams, "nvEncGetSequenceParams")?;
        let mut buf = vec![0u8; sys::NV_MAX_SEQ_HDR_LEN as usize];
        let mut out = 0u32;
        let mut p = sys::NV_ENC_SEQUENCE_PARAM_PAYLOAD {
            version: sys::NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER,
            inBufferSize: buf.len() as u32,
            spsppsBuffer: buf.as_mut_ptr() as *mut c_void,
            outSPSPPSPayloadSize: &mut out,
            ..Default::default()
        };
        unsafe { check("nvEncGetSequenceParams", get(self.raw, &mut p))? };
        buf.truncate(out as usize);
        Ok(buf)
    }

    fn bind(&self) -> Result<()> {
        self.device
            .bind()
            .map_err(|_| Error::Other("nvenc: cuCtxSetCurrent failed"))
    }

    fn registration(&mut self, ptr: CUdeviceptr, pitch: u32) -> Result<sys::NV_ENC_REGISTERED_PTR> {
        let register = entry(self.api.nvEncRegisterResource, "nvEncRegisterResource")?;
        let s = self.session.as_mut().expect("checked by caller");
        if let Some(r) = s
            .registered
            .iter()
            .find(|r| r.ptr == ptr && r.pitch == pitch)
        {
            return Ok(r.handle);
        }
        let mut rr = sys::NV_ENC_REGISTER_RESOURCE {
            version: sys::NV_ENC_REGISTER_RESOURCE_VER,
            resourceType: sys::NV_ENC_INPUT_RESOURCE_TYPE::CUDADEVICEPTR,
            width: s.params.width,
            height: s.params.height,
            pitch,
            resourceToRegister: ptr as usize as *mut c_void,
            bufferFormat: s.params.format,
            bufferUsage: sys::NV_ENC_BUFFER_USAGE::INPUT_IMAGE,
            ..Default::default()
        };
        unsafe { check("nvEncRegisterResource", register(self.raw, &mut rr))? };
        s.registered.push(Registration {
            ptr,
            pitch,
            handle: rr.registeredResource,
        });
        Ok(rr.registeredResource)
    }

    /// Encode one frame held in CUDA device memory at `frame` with row stride
    /// `pitch` bytes (a multiple of 4), laid out in the session's
    /// [`EncodeParams::format`] — for NV12, the interleaved chroma plane
    /// starts `pitch × height` bytes after the luma plane.
    ///
    /// The device buffer is registered with NVENC on first use and stays
    /// registered for the session. It must be an ordinary device allocation
    /// (`cuMemAlloc` / `cuMemAllocPitch`, or
    /// [`DeviceBuf::alloc_unpooled`](crate::drv::DeviceBuf::alloc_unpooled)):
    /// stream-ordered pool memory (`cuMemAllocAsync`, which
    /// [`DeviceBuf::alloc`](crate::drv::DeviceBuf::alloc) uses) is rejected by
    /// the driver with `NV_ENC_ERR_RESOURCE_REGISTER_FAILED`. Returns the
    /// packets that became ready —
    /// possibly none while the encoder holds frames back for B-frame
    /// reordering. Set `force_idr` to force an IDR picture.
    ///
    /// # Safety
    /// `frame` must point to a live allocation on this encoder's device of at
    /// least the size the format implies, fully written before the call, and
    /// must not be freed while it is registered (until the encoder drops).
    pub unsafe fn encode(
        &mut self,
        frame: CUdeviceptr,
        pitch: u32,
        timestamp: u64,
        force_idr: bool,
    ) -> Result<Vec<Packet>> {
        if self.session.is_none() {
            return Err(Error::InvalidArgument("nvenc: session not initialised"));
        }
        if pitch % 4 != 0 {
            return Err(Error::InvalidArgument(
                "nvenc: pitch must be a multiple of 4",
            ));
        }
        let map = entry(self.api.nvEncMapInputResource, "nvEncMapInputResource")?;
        let unmap = entry(self.api.nvEncUnmapInputResource, "nvEncUnmapInputResource")?;
        let encode = entry(self.api.nvEncEncodePicture, "nvEncEncodePicture")?;
        self.bind()?;
        let reg = self.registration(frame, pitch)?;
        let mut mp = sys::NV_ENC_MAP_INPUT_RESOURCE {
            version: sys::NV_ENC_MAP_INPUT_RESOURCE_VER,
            registeredResource: reg,
            ..Default::default()
        };
        unsafe { check("nvEncMapInputResource", map(self.raw, &mut mp))? };

        let s = self.session.as_mut().expect("checked above");
        if s.pending.len() >= s.bitstreams.len() {
            unsafe {
                let _ = unmap(self.raw, mp.mappedResource);
            }
            return Err(Error::Other(
                "nvenc: all bitstream buffers are pending; raise bitstream_buffers",
            ));
        }
        let bs = s.next;
        s.next = (s.next + 1) % s.bitstreams.len();
        let mut pic: Box<sys::NV_ENC_PIC_PARAMS> = Box::default();
        pic.version = sys::NV_ENC_PIC_PARAMS_VER;
        pic.inputWidth = s.params.width;
        pic.inputHeight = s.params.height;
        pic.inputPitch = pitch;
        pic.encodePicFlags = if force_idr {
            sys::NV_ENC_PIC_FLAGS::FORCEIDR.raw() | sys::NV_ENC_PIC_FLAGS::OUTPUT_SPSPPS.raw()
        } else {
            0
        };
        pic.frameIdx = s.frame_idx;
        pic.inputTimeStamp = timestamp;
        pic.inputBuffer = mp.mappedResource;
        pic.outputBitstream = s.bitstreams[bs];
        pic.bufferFmt = mp.mappedBufferFmt;
        pic.pictureStruct = sys::NV_ENC_PIC_STRUCT::FRAME;
        s.frame_idx = s.frame_idx.wrapping_add(1);

        let st = unsafe { encode(self.raw, &mut *pic) };
        let s = self.session.as_mut().expect("checked above");
        if st.is_ok() || st == Status::ERR_NEED_MORE_INPUT {
            s.pending.push_back(Pending {
                bitstream: bs,
                mapped: mp.mappedResource,
            });
        } else {
            unsafe {
                let _ = unmap(self.raw, mp.mappedResource);
            }
            return check("nvEncEncodePicture", st).map(|_| Vec::new());
        }
        if st.is_ok() {
            self.drain()
        } else {
            Ok(Vec::new())
        }
    }

    /// Signal end of stream (`NV_ENC_PIC_FLAG_EOS`) and return every packet
    /// the encoder was still holding.
    pub fn flush(&mut self) -> Result<Vec<Packet>> {
        if self.session.is_none() {
            return Ok(Vec::new());
        }
        let encode = entry(self.api.nvEncEncodePicture, "nvEncEncodePicture")?;
        self.bind()?;
        let mut pic: Box<sys::NV_ENC_PIC_PARAMS> = Box::default();
        pic.version = sys::NV_ENC_PIC_PARAMS_VER;
        pic.encodePicFlags = sys::NV_ENC_PIC_FLAGS::EOS.raw();
        unsafe { check("nvEncEncodePicture(EOS)", encode(self.raw, &mut *pic))? };
        self.drain()
    }

    /// Lock, copy out and unlock every pending bitstream, oldest first, and
    /// unmap the inputs they consumed.
    fn drain(&mut self) -> Result<Vec<Packet>> {
        let lock = entry(self.api.nvEncLockBitstream, "nvEncLockBitstream")?;
        let unlock = entry(self.api.nvEncUnlockBitstream, "nvEncUnlockBitstream")?;
        let unmap = entry(self.api.nvEncUnmapInputResource, "nvEncUnmapInputResource")?;
        let raw = self.raw;
        let s = self.session.as_mut().expect("checked by caller");
        let mut out = Vec::with_capacity(s.pending.len());
        while let Some(p) = s.pending.pop_front() {
            let buf = s.bitstreams[p.bitstream];
            let mut lb: Box<sys::NV_ENC_LOCK_BITSTREAM> = Box::default();
            lb.version = sys::NV_ENC_LOCK_BITSTREAM_VER;
            lb.outputBitstream = buf;
            let st = unsafe { lock(raw, &mut *lb) };
            let res = if st.is_ok() {
                let data = unsafe {
                    std::slice::from_raw_parts(
                        lb.bitstreamBufferPtr as *const u8,
                        lb.bitstreamSizeInBytes as usize,
                    )
                }
                .to_vec();
                unsafe {
                    let _ = unlock(raw, buf);
                }
                Ok(Packet {
                    data,
                    picture_type: lb.pictureType,
                    timestamp: lb.outputTimeStamp,
                    frame_idx: lb.frameIdx,
                })
            } else {
                Err(status_error(st))
            };
            unsafe {
                let _ = unmap(raw, p.mapped);
            }
            out.push(res?);
        }
        Ok(out)
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        let _ = self.device.bind();
        let a = self.api;
        if let Some(s) = self.session.take() {
            for p in s.pending {
                if let Some(f) = a.nvEncUnmapInputResource {
                    unsafe {
                        let _ = f(self.raw, p.mapped);
                    }
                }
            }
            for r in s.registered {
                if let Some(f) = a.nvEncUnregisterResource {
                    unsafe {
                        let _ = f(self.raw, r.handle);
                    }
                }
            }
            for b in s.bitstreams {
                if let Some(f) = a.nvEncDestroyBitstreamBuffer {
                    unsafe {
                        let _ = f(self.raw, b);
                    }
                }
            }
        }
        if let Some(f) = a.nvEncDestroyEncoder {
            unsafe {
                let _ = f(self.raw);
            }
        }
    }
}
