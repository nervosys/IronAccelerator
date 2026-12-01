//! Live tests for the NVDEC / NVENC hardware video engines.
//!
//! Skipped (printing `SKIPPED <fn>: <reason>`) when there is no CUDA device or
//! `nvcuvid` / `nvEncodeAPI` cannot be loaded.
//!
//! Run with: `cargo test -p ironaccelerator-cuda --test nvcodec -- --nocapture`.

use ironaccelerator_cuda::drv::{Device, DeviceBuf, Stream};
use ironaccelerator_cuda::nvdec::{
    ChromaFormat, Codec as DecCodec, Decoder, DecoderCaps, DecoderConfig, DisplayInfo,
    ParserHandler, PicParams, VideoFormat, VideoParser,
};
use ironaccelerator_cuda::nvenc::{BufferFormat, Codec, EncodeParams, Encoder, Preset, Tuning};
use std::sync::Arc;

static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn device(test: &str) -> Option<Arc<Device>> {
    match Device::count() {
        Ok(n) if n > 0 => Some(Device::open(0).unwrap()),
        Ok(_) => {
            println!("SKIPPED {test}: no CUDA device");
            None
        }
        Err(e) => {
            println!("SKIPPED {test}: CUDA unavailable ({e})");
            None
        }
    }
}

fn nvdec_ready(test: &str) -> Option<Arc<Device>> {
    let dev = device(test)?;
    if !ironaccelerator_cuda::nvdec::is_available() {
        println!("SKIPPED {test}: nvcuvid not loadable");
        return None;
    }
    Some(dev)
}

fn nvenc_ready(test: &str) -> Option<Arc<Device>> {
    let dev = device(test)?;
    if !ironaccelerator_cuda::nvenc::is_available() {
        println!(
            "SKIPPED {test}: nvEncodeAPI unavailable ({:?})",
            iron_cuda_sys::nvenc::api().err()
        );
        return None;
    }
    Some(dev)
}

const W: u32 = 256;
const H: u32 = 256;

/// Synthetic NV12 frame: a diagonal luma gradient shifted by `f`, flat chroma.
fn nv12_gradient(f: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity((W * H * 3 / 2) as usize);
    for y in 0..H {
        for x in 0..W {
            let t = (x + y + 8 * f) % 512;
            v.push((16 + t * 219 / 511) as u8);
        }
    }
    v.resize((W * H * 3 / 2) as usize, 128);
    v
}

/// A plain `cuMemAlloc` buffer. NVENC registers ordinary device allocations;
/// stream-ordered pool memory (`cuMemAllocAsync`, which `DeviceBuf` uses) is
/// rejected with `NV_ENC_ERR_RESOURCE_REGISTER_FAILED`.
struct RawBuf(u64);

impl RawBuf {
    fn from_host(dev: &Device, src: &[u8]) -> Self {
        let d = iron_cuda_sys::driver::fns().unwrap();
        dev.bind().unwrap();
        let mut p = 0u64;
        unsafe {
            (d.cuMemAlloc_v2)(&mut p, src.len()).ok().unwrap();
            (d.cuMemcpyHtoD_v2)(p, src.as_ptr() as *const _, src.len())
                .ok()
                .unwrap();
        }
        Self(p)
    }
}

impl Drop for RawBuf {
    fn drop(&mut self) {
        let d = iron_cuda_sys::driver::fns().unwrap();
        unsafe {
            let _ = (d.cuMemFree_v2)(self.0);
        }
    }
}

fn starts_with_start_code(b: &[u8]) -> bool {
    b.starts_with(&[0, 0, 0, 1]) || b.starts_with(&[0, 0, 1])
}

#[test]
fn decoder_caps_h264_hevc10_av1() {
    let _g = gpu_lock();
    let Some(dev) = nvdec_ready("decoder_caps_h264_hevc10_av1") else {
        return;
    };
    for (codec, bit_depth) in [
        (DecCodec::H264, 8),
        (DecCodec::HEVC, 10),
        (DecCodec::AV1, 8),
    ] {
        let c = DecoderCaps::query_on(&dev, codec, ChromaFormat::_420, bit_depth).unwrap();
        println!(
            "nvdec caps {codec:?} 4:2:0 {bit_depth}-bit: supported={} engines={} \
             min={}x{} max={}x{} max_mb={} output_mask={:#x}",
            c.supported,
            c.num_engines,
            c.min_width,
            c.min_height,
            c.max_width,
            c.max_height,
            c.max_mb_count,
            c.output_format_mask
        );
        assert!(
            c.supported,
            "{codec:?} {bit_depth}-bit should decode on this GPU"
        );
        assert!(c.max_width >= 4096 && c.max_height >= 2160, "{c:?}");
        assert!(c.fits(W, H));
    }
    // A combination NVDEC does not do reports all-zero.
    let none = DecoderCaps::query_on(&dev, DecCodec::H264, ChromaFormat::_444, 12).unwrap();
    assert!(!none.supported && none.max_width == 0);
}

#[test]
fn decoder_create_destroy_loop() {
    let _g = gpu_lock();
    let Some(dev) = nvdec_ready("decoder_create_destroy_loop") else {
        return;
    };
    for _ in 0..8 {
        let d = Decoder::new(dev.clone(), DecoderConfig::new(DecCodec::H264, 1920, 1080)).unwrap();
        assert!(!d.raw().0.is_null());
    }
    let lock = ironaccelerator_cuda::nvdec::CtxLock::new(dev.clone()).unwrap();
    drop(lock.lock().unwrap());
    let mut cfg = DecoderConfig::new(DecCodec::HEVC, 640, 480);
    cfg.ctx_lock = Some(lock);
    drop(Decoder::new(dev, cfg).unwrap());
}

#[test]
fn encoder_session_lifecycle_and_caps() {
    let _g = gpu_lock();
    let Some(dev) = nvenc_ready("encoder_session_lifecycle_and_caps") else {
        return;
    };
    let (driver, bound) = ironaccelerator_cuda::nvenc::api_version().unwrap();
    println!(
        "nvenc API bound {}.{}, driver max {}.{}",
        bound.0, bound.1, driver.0, driver.1
    );
    assert!(driver >= bound);

    // Open and close repeatedly: sessions must not leak (GeForce boards cap
    // concurrent sessions, so a leak would make later opens fail).
    for _ in 0..12 {
        drop(Encoder::open(dev.clone()).unwrap());
    }

    let enc = Encoder::open(dev.clone()).unwrap();
    let codecs = enc.codecs().unwrap();
    println!("nvenc codecs: {codecs:?}");
    assert!(codecs.contains(&Codec::H264) && codecs.contains(&Codec::Hevc));
    for &codec in &codecs {
        let caps = enc.caps(codec).unwrap();
        let fmts = enc.input_formats(codec).unwrap();
        let presets = enc.presets(codec).unwrap();
        let profiles = enc.profile_guids(codec).unwrap();
        println!(
            "nvenc {codec:?}: {caps:?}\n  input formats: {fmts:?}\n  presets: {presets:?} ({} profiles)",
            profiles.len()
        );
        assert!(caps.max_width >= 4096 && caps.max_height >= 2048);
        assert!(fmts.contains(&BufferFormat::NV12));
        assert_eq!(presets.len(), 7);
        let cfg = enc
            .preset_config(codec, Preset::P1, Tuning::LOW_LATENCY)
            .unwrap();
        println!(
            "  P1/LL config: gop={} frameIntervalP={} rc={:?} profile={:?}",
            cfg.gopLength, cfg.frameIntervalP, cfg.rcParams.rateControlMode, cfg.profileGUID
        );
        assert!(
            cfg.gopLength != 0 && cfg.frameIntervalP == 1,
            "low-latency preset is IPP"
        );
    }
    let h264 = enc.caps(Codec::H264).unwrap();
    assert!(h264.lossless, "H.264 lossless is reported on Ampere");
    let hevc = enc.caps(Codec::Hevc).unwrap();
    assert!(hevc.ten_bit, "HEVC 10-bit is reported on Ampere");
}

/// Encode `n` gradient frames of H.264 NV12 at 256×256, low latency.
fn encode_h264(dev: &Arc<Device>, n: u32) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut enc = Encoder::open(dev.clone()).unwrap();
    let mut p = EncodeParams::new(Codec::H264, W, H, BufferFormat::NV12);
    p.preset = Preset::P3;
    p.tuning = Tuning::LOW_LATENCY;
    enc.initialize(p).unwrap();
    let sps = enc.sequence_params().unwrap();
    assert!(starts_with_start_code(&sps), "SPS/PPS {sps:02x?}");

    let mut bitstream = Vec::new();
    let mut sources = Vec::new();
    let mut packets = 0;
    let mut bufs = Vec::new();
    for f in 0..n {
        let src = nv12_gradient(f);
        let buf = RawBuf::from_host(dev, &src);
        let out = match unsafe { enc.encode(buf.0, W, f as u64, false) } {
            Ok(o) => o,
            Err(e) => panic!("encode: {e:?} — {:?}", enc.last_error()),
        };
        for pk in out {
            assert!(!pk.data.is_empty());
            assert!(starts_with_start_code(&pk.data), "{:02x?}", &pk.data[..8]);
            packets += 1;
            bitstream.extend_from_slice(&pk.data);
        }
        sources.push(src);
        bufs.push(buf); // stays registered until the encoder drops
    }
    for pk in enc.flush().unwrap() {
        packets += 1;
        bitstream.extend_from_slice(&pk.data);
    }
    assert_eq!(packets, n, "one packet per frame");
    drop(enc);
    drop(bufs);
    (bitstream, sources)
}

#[test]
fn encode_h264_nv12_from_device() {
    let _g = gpu_lock();
    let Some(dev) = nvenc_ready("encode_h264_nv12_from_device") else {
        return;
    };
    for round in 0..3 {
        let (bs, _) = encode_h264(&dev, 5);
        if round == 0 {
            println!(
                "nvenc H.264 256x256 NV12 x5: {} bytes, head {:02x?}",
                bs.len(),
                &bs[..8]
            );
        }
        assert!(starts_with_start_code(&bs));
    }
}

#[test]
fn encode_hevc_argb_from_device() {
    let _g = gpu_lock();
    let Some(dev) = nvenc_ready("encode_hevc_argb_from_device") else {
        return;
    };
    let mut enc = Encoder::open(dev.clone()).unwrap();
    enc.initialize(EncodeParams::new(Codec::Hevc, W, H, BufferFormat::ARGB))
        .unwrap();
    let argb: Vec<u8> = (0..W * H)
        .flat_map(|i| [(i % W) as u8, (i / W) as u8, 0x80, 0xff])
        .collect();
    // `DeviceBuf::alloc_unpooled` (plain `cuMemAlloc`) is the safe-crate
    // allocation NVENC accepts; pool memory is rejected.
    let stream = Stream::new(dev.clone()).unwrap();
    let mut buf = DeviceBuf::<u8>::alloc_unpooled(stream, argb.len()).unwrap();
    assert!(!buf.is_stream_ordered());
    buf.copy_from_host_sync(&argb).unwrap();
    let mut total = 0;
    for f in 0..3 {
        for pk in unsafe { enc.encode(buf.device_ptr(), W * 4, f, f == 0) }.unwrap() {
            assert!(starts_with_start_code(&pk.data));
            total += pk.data.len();
        }
    }
    for pk in enc.flush().unwrap() {
        total += pk.data.len();
    }
    println!("nvenc HEVC 256x256 ARGB x3: {total} bytes");
    assert!(total > 0);
}

struct RoundTrip {
    dev: Arc<Device>,
    decoder: Option<Decoder>,
    frames: Vec<Vec<u8>>,
    eos: bool,
}

impl ParserHandler for RoundTrip {
    fn sequence(&mut self, format: &VideoFormat) -> i32 {
        let cfg = DecoderConfig::from_format(format);
        let n = cfg.num_decode_surfaces as i32;
        match Decoder::new(self.dev.clone(), cfg) {
            Ok(d) => {
                self.decoder = Some(d);
                n
            }
            Err(_) => 0,
        }
    }
    fn decode(&mut self, pic: &PicParams) -> bool {
        let Some(d) = &self.decoder else { return false };
        unsafe { d.decode_picture(pic) }.is_ok()
    }
    fn display(&mut self, info: Option<&DisplayInfo>) -> bool {
        let Some(info) = info else {
            self.eos = true;
            return true;
        };
        let Some(d) = &self.decoder else { return false };
        match d.map_frame(info).and_then(|m| m.copy_to_host()) {
            Ok(f) => {
                self.frames.push(f);
                true
            }
            Err(_) => false,
        }
    }
}

#[test]
fn h264_round_trip_nvenc_to_nvdec() {
    let _g = gpu_lock();
    let Some(dev) = nvenc_ready("h264_round_trip_nvenc_to_nvdec") else {
        return;
    };
    if nvdec_ready("h264_round_trip_nvenc_to_nvdec").is_none() {
        return;
    }
    for round in 0..3 {
        let (bs, sources) = encode_h264(&dev, 5);
        let mut parser = VideoParser::new(
            DecCodec::H264,
            1,
            0,
            RoundTrip {
                dev: dev.clone(),
                decoder: None,
                frames: Vec::new(),
                eos: false,
            },
        )
        .unwrap();
        parser.parse(&bs, None).unwrap();
        parser.flush().unwrap();
        let h = parser.handler();
        assert!(h.eos, "parser should report end of stream");
        assert_eq!(h.frames.len(), sources.len(), "every frame decoded");
        let luma = (W * H) as usize;
        let mut worst = 0.0f64;
        for (dec, src) in h.frames.iter().zip(&sources) {
            assert_eq!(dec.len(), src.len());
            let mae = dec[..luma]
                .iter()
                .zip(&src[..luma])
                .map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs() as f64)
                .sum::<f64>()
                / luma as f64;
            worst = worst.max(mae);
        }
        if round == 0 {
            let st = h.decoder.as_ref().unwrap().decode_status(0);
            println!(
                "round trip H.264 {}x{}: {} bytes -> {} frames, worst luma MAE {worst:.3}, \
                 decode_status(0) = {st:?}",
                W,
                H,
                bs.len(),
                h.frames.len()
            );
        }
        assert!(worst < 4.0, "luma mean abs error {worst}");
    }
}
