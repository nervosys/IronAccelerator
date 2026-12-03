//! FFI declarations for the Android Neural Networks API
//! (`android/NeuralNetworks.h`, `android/NeuralNetworksTypes.h`), checked
//! against NDK r27c (27.2.12479018). `tests/header_values.rs` pins the
//! values and layouts.
//!
//! Every entry point is resolved from `libneuralnetworks.so` at first use;
//! nothing links at build time.

#![allow(non_snake_case, missing_docs)]

use core::ffi::{c_char, c_int, c_void};

use libloading::Library;
use once_cell::sync::OnceCell;

use crate::code::nn_code;

macro_rules! opaque {
    ($($name:ident),* $(,)?) => { $(
        #[repr(C)]
        pub struct $name { _p: [u8; 0] }
    )* };
}
opaque!(
    ANeuralNetworksModel,
    ANeuralNetworksCompilation,
    ANeuralNetworksExecution,
    ANeuralNetworksEvent,
    ANeuralNetworksDevice,
    ANeuralNetworksMemory,
    ANeuralNetworksBurst,
);

/// `ANeuralNetworksOperandType`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ANeuralNetworksOperandType {
    /// An [`OperandCode`] value.
    pub type_: i32,
    pub dimensionCount: u32,
    pub dimensions: *const u32,
    pub scale: f32,
    pub zeroPoint: i32,
}

/// `ANEURALNETWORKS_BYTE_SIZE_OF_CACHE_TOKEN`.
pub const BYTE_SIZE_OF_CACHE_TOKEN: usize = 32;
/// `ANEURALNETWORKS_MAX_SIZE_OF_IMMEDIATELY_COPIED_VALUES`: operand values
/// up to this size are copied by `setOperandValue`; larger ones are
/// referenced and must outlive the model.
pub const MAX_SIZE_OF_IMMEDIATELY_COPIED_VALUES: usize = 128;

nn_code! {
    /// `ResultCode`.
    pub struct ResultCode {
        NoError = 0,
        OutOfMemory = 1,
        Incomplete = 2,
        UnexpectedNull = 3,
        BadData = 4,
        OpFailed = 5,
        BadState = 6,
        Unmappable = 7,
        OutputInsufficientSize = 8,
        UnavailableDevice = 9,
        MissedDeadlineTransient = 10,
        MissedDeadlinePersistent = 11,
        ResourceExhaustedTransient = 12,
        ResourceExhaustedPersistent = 13,
        DeadObject = 14,
    }
}

nn_code! {
    /// `OperandCode`.
    pub struct OperandCode {
        Float32 = 0,
        Int32 = 1,
        Uint32 = 2,
        TensorFloat32 = 3,
        TensorInt32 = 4,
        TensorQuant8Asymm = 5,
        Bool = 6,
        TensorQuant16Symm = 7,
        TensorFloat16 = 8,
        TensorBool8 = 9,
        Float16 = 10,
        TensorQuant8SymmPerChannel = 11,
        TensorQuant16Asymm = 12,
        TensorQuant8Symm = 13,
        TensorQuant8AsymmSigned = 14,
        Model = 15,
    }
}

nn_code! {
    /// `OperationCode` — the operation types `ANeuralNetworksModel_addOperation`
    /// accepts. NNAPI implements them; this crate only names them.
    pub struct OperationCode {
        /// `ANEURALNETWORKS_ADD`.
        Add = 0,
        /// `ANEURALNETWORKS_AVERAGE_POOL_2D`.
        AveragePool2d = 1,
        /// `ANEURALNETWORKS_CONCATENATION`.
        Concatenation = 2,
        /// `ANEURALNETWORKS_CONV_2D`.
        Conv2d = 3,
        /// `ANEURALNETWORKS_DEPTHWISE_CONV_2D`.
        DepthwiseConv2d = 4,
        /// `ANEURALNETWORKS_DEPTH_TO_SPACE`.
        DepthToSpace = 5,
        /// `ANEURALNETWORKS_DEQUANTIZE`.
        Dequantize = 6,
        /// `ANEURALNETWORKS_EMBEDDING_LOOKUP`.
        EmbeddingLookup = 7,
        /// `ANEURALNETWORKS_FLOOR`.
        Floor = 8,
        /// `ANEURALNETWORKS_FULLY_CONNECTED`.
        FullyConnected = 9,
        /// `ANEURALNETWORKS_HASHTABLE_LOOKUP`.
        HashtableLookup = 10,
        /// `ANEURALNETWORKS_L2_NORMALIZATION`.
        L2Normalization = 11,
        /// `ANEURALNETWORKS_L2_POOL_2D`.
        L2Pool2d = 12,
        /// `ANEURALNETWORKS_LOCAL_RESPONSE_NORMALIZATION`.
        LocalResponseNormalization = 13,
        /// `ANEURALNETWORKS_LOGISTIC`.
        Logistic = 14,
        /// `ANEURALNETWORKS_LSH_PROJECTION`.
        LshProjection = 15,
        /// `ANEURALNETWORKS_LSTM`.
        Lstm = 16,
        /// `ANEURALNETWORKS_MAX_POOL_2D`.
        MaxPool2d = 17,
        /// `ANEURALNETWORKS_MUL`.
        Mul = 18,
        /// `ANEURALNETWORKS_RELU`.
        Relu = 19,
        /// `ANEURALNETWORKS_RELU1`.
        Relu1 = 20,
        /// `ANEURALNETWORKS_RELU6`.
        Relu6 = 21,
        /// `ANEURALNETWORKS_RESHAPE`.
        Reshape = 22,
        /// `ANEURALNETWORKS_RESIZE_BILINEAR`.
        ResizeBilinear = 23,
        /// `ANEURALNETWORKS_RNN`.
        Rnn = 24,
        /// `ANEURALNETWORKS_SOFTMAX`.
        Softmax = 25,
        /// `ANEURALNETWORKS_SPACE_TO_DEPTH`.
        SpaceToDepth = 26,
        /// `ANEURALNETWORKS_SVDF`.
        Svdf = 27,
        /// `ANEURALNETWORKS_TANH`.
        Tanh = 28,
        /// `ANEURALNETWORKS_BATCH_TO_SPACE_ND`.
        BatchToSpaceNd = 29,
        /// `ANEURALNETWORKS_DIV`.
        Div = 30,
        /// `ANEURALNETWORKS_MEAN`.
        Mean = 31,
        /// `ANEURALNETWORKS_PAD`.
        Pad = 32,
        /// `ANEURALNETWORKS_SPACE_TO_BATCH_ND`.
        SpaceToBatchNd = 33,
        /// `ANEURALNETWORKS_SQUEEZE`.
        Squeeze = 34,
        /// `ANEURALNETWORKS_STRIDED_SLICE`.
        StridedSlice = 35,
        /// `ANEURALNETWORKS_SUB`.
        Sub = 36,
        /// `ANEURALNETWORKS_TRANSPOSE`.
        Transpose = 37,
        /// `ANEURALNETWORKS_ABS`.
        Abs = 38,
        /// `ANEURALNETWORKS_ARGMAX`.
        Argmax = 39,
        /// `ANEURALNETWORKS_ARGMIN`.
        Argmin = 40,
        /// `ANEURALNETWORKS_AXIS_ALIGNED_BBOX_TRANSFORM`.
        AxisAlignedBboxTransform = 41,
        /// `ANEURALNETWORKS_BIDIRECTIONAL_SEQUENCE_LSTM`.
        BidirectionalSequenceLstm = 42,
        /// `ANEURALNETWORKS_BIDIRECTIONAL_SEQUENCE_RNN`.
        BidirectionalSequenceRnn = 43,
        /// `ANEURALNETWORKS_BOX_WITH_NMS_LIMIT`.
        BoxWithNmsLimit = 44,
        /// `ANEURALNETWORKS_CAST`.
        Cast = 45,
        /// `ANEURALNETWORKS_CHANNEL_SHUFFLE`.
        ChannelShuffle = 46,
        /// `ANEURALNETWORKS_DETECTION_POSTPROCESSING`.
        DetectionPostprocessing = 47,
        /// `ANEURALNETWORKS_EQUAL`.
        Equal = 48,
        /// `ANEURALNETWORKS_EXP`.
        Exp = 49,
        /// `ANEURALNETWORKS_EXPAND_DIMS`.
        ExpandDims = 50,
        /// `ANEURALNETWORKS_GATHER`.
        Gather = 51,
        /// `ANEURALNETWORKS_GENERATE_PROPOSALS`.
        GenerateProposals = 52,
        /// `ANEURALNETWORKS_GREATER`.
        Greater = 53,
        /// `ANEURALNETWORKS_GREATER_EQUAL`.
        GreaterEqual = 54,
        /// `ANEURALNETWORKS_GROUPED_CONV_2D`.
        GroupedConv2d = 55,
        /// `ANEURALNETWORKS_HEATMAP_MAX_KEYPOINT`.
        HeatmapMaxKeypoint = 56,
        /// `ANEURALNETWORKS_INSTANCE_NORMALIZATION`.
        InstanceNormalization = 57,
        /// `ANEURALNETWORKS_LESS`.
        Less = 58,
        /// `ANEURALNETWORKS_LESS_EQUAL`.
        LessEqual = 59,
        /// `ANEURALNETWORKS_LOG`.
        Log = 60,
        /// `ANEURALNETWORKS_LOGICAL_AND`.
        LogicalAnd = 61,
        /// `ANEURALNETWORKS_LOGICAL_NOT`.
        LogicalNot = 62,
        /// `ANEURALNETWORKS_LOGICAL_OR`.
        LogicalOr = 63,
        /// `ANEURALNETWORKS_LOG_SOFTMAX`.
        LogSoftmax = 64,
        /// `ANEURALNETWORKS_MAXIMUM`.
        Maximum = 65,
        /// `ANEURALNETWORKS_MINIMUM`.
        Minimum = 66,
        /// `ANEURALNETWORKS_NEG`.
        Neg = 67,
        /// `ANEURALNETWORKS_NOT_EQUAL`.
        NotEqual = 68,
        /// `ANEURALNETWORKS_PAD_V2`.
        PadV2 = 69,
        /// `ANEURALNETWORKS_POW`.
        Pow = 70,
        /// `ANEURALNETWORKS_PRELU`.
        Prelu = 71,
        /// `ANEURALNETWORKS_QUANTIZE`.
        Quantize = 72,
        /// `ANEURALNETWORKS_QUANTIZED_16BIT_LSTM`.
        Quantized16bitLstm = 73,
        /// `ANEURALNETWORKS_RANDOM_MULTINOMIAL`.
        RandomMultinomial = 74,
        /// `ANEURALNETWORKS_REDUCE_ALL`.
        ReduceAll = 75,
        /// `ANEURALNETWORKS_REDUCE_ANY`.
        ReduceAny = 76,
        /// `ANEURALNETWORKS_REDUCE_MAX`.
        ReduceMax = 77,
        /// `ANEURALNETWORKS_REDUCE_MIN`.
        ReduceMin = 78,
        /// `ANEURALNETWORKS_REDUCE_PROD`.
        ReduceProd = 79,
        /// `ANEURALNETWORKS_REDUCE_SUM`.
        ReduceSum = 80,
        /// `ANEURALNETWORKS_ROI_ALIGN`.
        RoiAlign = 81,
        /// `ANEURALNETWORKS_ROI_POOLING`.
        RoiPooling = 82,
        /// `ANEURALNETWORKS_RSQRT`.
        Rsqrt = 83,
        /// `ANEURALNETWORKS_SELECT`.
        Select = 84,
        /// `ANEURALNETWORKS_SIN`.
        Sin = 85,
        /// `ANEURALNETWORKS_SLICE`.
        Slice = 86,
        /// `ANEURALNETWORKS_SPLIT`.
        Split = 87,
        /// `ANEURALNETWORKS_SQRT`.
        Sqrt = 88,
        /// `ANEURALNETWORKS_TILE`.
        Tile = 89,
        /// `ANEURALNETWORKS_TOPK_V2`.
        TopkV2 = 90,
        /// `ANEURALNETWORKS_TRANSPOSE_CONV_2D`.
        TransposeConv2d = 91,
        /// `ANEURALNETWORKS_UNIDIRECTIONAL_SEQUENCE_LSTM`.
        UnidirectionalSequenceLstm = 92,
        /// `ANEURALNETWORKS_UNIDIRECTIONAL_SEQUENCE_RNN`.
        UnidirectionalSequenceRnn = 93,
        /// `ANEURALNETWORKS_RESIZE_NEAREST_NEIGHBOR`.
        ResizeNearestNeighbor = 94,
        /// `ANEURALNETWORKS_QUANTIZED_LSTM`.
        QuantizedLstm = 95,
        /// `ANEURALNETWORKS_IF`.
        If = 96,
        /// `ANEURALNETWORKS_WHILE`.
        While = 97,
        /// `ANEURALNETWORKS_ELU`.
        Elu = 98,
        /// `ANEURALNETWORKS_HARD_SWISH`.
        HardSwish = 99,
        /// `ANEURALNETWORKS_FILL`.
        Fill = 100,
        /// `ANEURALNETWORKS_RANK`.
        Rank = 101,
        /// `ANEURALNETWORKS_BATCH_MATMUL`.
        BatchMatmul = 102,
        /// `ANEURALNETWORKS_PACK`.
        Pack = 103,
        /// `ANEURALNETWORKS_MIRROR_PAD`.
        MirrorPad = 104,
        /// `ANEURALNETWORKS_REVERSE`.
        Reverse = 105,
    }
}

nn_code! {
    /// `FuseCode` — the activation scalar many operations take.
    pub struct FuseCode {
        None = 0,
        Relu = 1,
        Relu1 = 2,
        Relu6 = 3,
    }
}

nn_code! {
    /// `PreferenceCode`.
    pub struct PreferenceCode {
        LowPower = 0,
        FastSingleAnswer = 1,
        SustainedSpeed = 2,
    }
}

nn_code! {
    /// `PriorityCode`.
    pub struct PriorityCode {
        Low = 90,
        Medium = 100,
        High = 110,
    }
}

nn_code! {
    /// `DeviceTypeCode`.
    pub struct DeviceTypeCode {
        Unknown = 0,
        Other = 1,
        Cpu = 2,
        Gpu = 3,
        Accelerator = 4,
    }
}

/// `FeatureLevelCode` values (`ANeuralNetworksDevice_getFeatureLevel`,
/// `ANeuralNetworks_getRuntimeFeatureLevel`). Levels 1–5 are Android API
/// levels; from level 6 they are `1000000 + n`.
pub mod feature_level {
    pub const LEVEL_1: i64 = 27;
    pub const LEVEL_2: i64 = 28;
    pub const LEVEL_3: i64 = 29;
    pub const LEVEL_4: i64 = 30;
    pub const LEVEL_5: i64 = 31;
    pub const LEVEL_6: i64 = 1000006;
    pub const LEVEL_7: i64 = 1000007;
    pub const LEVEL_8: i64 = 1000008;
}

/// The resolved entry points. Functions introduced after API 29 (Android 10)
/// are `Option`: an older `libneuralnetworks.so` lacks them.
pub struct Fns {
    _lib: Library,
    // Devices (API 29).
    pub ANeuralNetworks_getDeviceCount: unsafe extern "C" fn(*mut u32) -> c_int,
    pub ANeuralNetworks_getDevice:
        unsafe extern "C" fn(u32, *mut *mut ANeuralNetworksDevice) -> c_int,
    pub ANeuralNetworksDevice_getName:
        unsafe extern "C" fn(*const ANeuralNetworksDevice, *mut *const c_char) -> c_int,
    pub ANeuralNetworksDevice_getType:
        unsafe extern "C" fn(*const ANeuralNetworksDevice, *mut i32) -> c_int,
    pub ANeuralNetworksDevice_getVersion:
        unsafe extern "C" fn(*const ANeuralNetworksDevice, *mut *const c_char) -> c_int,
    pub ANeuralNetworksDevice_getFeatureLevel:
        unsafe extern "C" fn(*const ANeuralNetworksDevice, *mut i64) -> c_int,
    /// API 30.
    pub ANeuralNetworksDevice_wait:
        Option<unsafe extern "C" fn(*const ANeuralNetworksDevice) -> c_int>,
    /// API 31.
    pub ANeuralNetworks_getRuntimeFeatureLevel: Option<unsafe extern "C" fn() -> i64>,

    // Model (API 27, except as noted).
    pub ANeuralNetworksModel_create: unsafe extern "C" fn(*mut *mut ANeuralNetworksModel) -> c_int,
    pub ANeuralNetworksModel_free: unsafe extern "C" fn(*mut ANeuralNetworksModel),
    pub ANeuralNetworksModel_finish: unsafe extern "C" fn(*mut ANeuralNetworksModel) -> c_int,
    pub ANeuralNetworksModel_addOperand:
        unsafe extern "C" fn(*mut ANeuralNetworksModel, *const ANeuralNetworksOperandType) -> c_int,
    pub ANeuralNetworksModel_setOperandValue:
        unsafe extern "C" fn(*mut ANeuralNetworksModel, i32, *const c_void, usize) -> c_int,
    pub ANeuralNetworksModel_addOperation: unsafe extern "C" fn(
        *mut ANeuralNetworksModel,
        i32,
        u32,
        *const u32,
        u32,
        *const u32,
    ) -> c_int,
    pub ANeuralNetworksModel_identifyInputsAndOutputs:
        unsafe extern "C" fn(*mut ANeuralNetworksModel, u32, *const u32, u32, *const u32) -> c_int,
    /// API 28.
    pub ANeuralNetworksModel_relaxComputationFloat32toFloat16:
        Option<unsafe extern "C" fn(*mut ANeuralNetworksModel, bool) -> c_int>,
    /// API 29.
    pub ANeuralNetworksModel_getSupportedOperationsForDevices: unsafe extern "C" fn(
        *const ANeuralNetworksModel,
        *const *const ANeuralNetworksDevice,
        u32,
        *mut bool,
    ) -> c_int,

    // Compilation.
    pub ANeuralNetworksCompilation_create: unsafe extern "C" fn(
        *mut ANeuralNetworksModel,
        *mut *mut ANeuralNetworksCompilation,
    ) -> c_int,
    /// API 29.
    pub ANeuralNetworksCompilation_createForDevices: unsafe extern "C" fn(
        *mut ANeuralNetworksModel,
        *const *const ANeuralNetworksDevice,
        u32,
        *mut *mut ANeuralNetworksCompilation,
    ) -> c_int,
    pub ANeuralNetworksCompilation_free: unsafe extern "C" fn(*mut ANeuralNetworksCompilation),
    pub ANeuralNetworksCompilation_setPreference:
        unsafe extern "C" fn(*mut ANeuralNetworksCompilation, i32) -> c_int,
    /// API 29.
    pub ANeuralNetworksCompilation_setCaching:
        unsafe extern "C" fn(*mut ANeuralNetworksCompilation, *const c_char, *const u8) -> c_int,
    /// API 30.
    pub ANeuralNetworksCompilation_setPriority:
        Option<unsafe extern "C" fn(*mut ANeuralNetworksCompilation, c_int) -> c_int>,
    /// API 30.
    pub ANeuralNetworksCompilation_setTimeout:
        Option<unsafe extern "C" fn(*mut ANeuralNetworksCompilation, u64) -> c_int>,
    pub ANeuralNetworksCompilation_finish:
        unsafe extern "C" fn(*mut ANeuralNetworksCompilation) -> c_int,

    // Execution.
    pub ANeuralNetworksExecution_create: unsafe extern "C" fn(
        *mut ANeuralNetworksCompilation,
        *mut *mut ANeuralNetworksExecution,
    ) -> c_int,
    pub ANeuralNetworksExecution_free: unsafe extern "C" fn(*mut ANeuralNetworksExecution),
    pub ANeuralNetworksExecution_setInput: unsafe extern "C" fn(
        *mut ANeuralNetworksExecution,
        i32,
        *const ANeuralNetworksOperandType,
        *const c_void,
        usize,
    ) -> c_int,
    pub ANeuralNetworksExecution_setOutput: unsafe extern "C" fn(
        *mut ANeuralNetworksExecution,
        i32,
        *const ANeuralNetworksOperandType,
        *mut c_void,
        usize,
    ) -> c_int,
    /// API 29.
    pub ANeuralNetworksExecution_compute:
        unsafe extern "C" fn(*mut ANeuralNetworksExecution) -> c_int,
    pub ANeuralNetworksExecution_startCompute: unsafe extern "C" fn(
        *mut ANeuralNetworksExecution,
        *mut *mut ANeuralNetworksEvent,
    ) -> c_int,
    /// API 29.
    pub ANeuralNetworksExecution_getOutputOperandRank:
        unsafe extern "C" fn(*mut ANeuralNetworksExecution, i32, *mut u32) -> c_int,
    /// API 29.
    pub ANeuralNetworksExecution_getOutputOperandDimensions:
        unsafe extern "C" fn(*mut ANeuralNetworksExecution, i32, *mut u32) -> c_int,
    pub ANeuralNetworksEvent_wait: unsafe extern "C" fn(*mut ANeuralNetworksEvent) -> c_int,
    pub ANeuralNetworksEvent_free: unsafe extern "C" fn(*mut ANeuralNetworksEvent),
}

// The table holds only function pointers and the library handle.
unsafe impl Send for Fns {}
unsafe impl Sync for Fns {}

/// Why `libneuralnetworks.so` could not be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    /// No candidate library opened.
    LibraryNotFound { tried: Vec<String>, last: String },
    /// A required (API 29) symbol is missing: the library predates Android 10.
    SymbolMissing(&'static str),
}

impl core::fmt::Display for LoadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            LoadError::LibraryNotFound { tried, last } => {
                write!(f, "could not load any of {tried:?}: last error = {last}")
            }
            LoadError::SymbolMissing(s) => write!(f, "libneuralnetworks.so: missing symbol `{s}`"),
        }
    }
}

impl std::error::Error for LoadError {}

/// Library names tried, in order: `IRON_NNAPI_LIBDIR/<name>` first when that
/// variable is set, then the system loader.
pub const LIBRARY_NAMES: &[&str] = &["libneuralnetworks.so"];

static FNS: OnceCell<Result<Fns, LoadError>> = OnceCell::new();

/// The resolved table, loading it on first call.
pub fn fns() -> Result<&'static Fns, &'static LoadError> {
    FNS.get_or_init(load).as_ref()
}

fn open() -> Result<Library, LoadError> {
    let mut tried = Vec::new();
    let mut last = String::new();
    let mut paths: Vec<std::path::PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("IRON_NNAPI_LIBDIR").filter(|d| !d.is_empty()) {
        let dir = std::path::PathBuf::from(dir);
        paths.extend(LIBRARY_NAMES.iter().map(|n| dir.join(n)));
    }
    paths.extend(LIBRARY_NAMES.iter().map(std::path::PathBuf::from));
    for p in paths {
        tried.push(p.display().to_string());
        match unsafe { Library::new(&p) } {
            Ok(l) => return Ok(l),
            Err(e) => last = e.to_string(),
        }
    }
    Err(LoadError::LibraryNotFound { tried, last })
}

fn load() -> Result<Fns, LoadError> {
    let lib = open()?;
    macro_rules! req {
        ($name:ident) => {
            *unsafe { lib.get(concat!(stringify!($name), "\0").as_bytes()) }
                .map_err(|_| LoadError::SymbolMissing(stringify!($name)))?
        };
    }
    macro_rules! opt {
        ($name:ident) => {
            unsafe { lib.get(concat!(stringify!($name), "\0").as_bytes()) }
                .ok()
                .map(|s| *s)
        };
    }
    Ok(Fns {
        ANeuralNetworks_getDeviceCount: req!(ANeuralNetworks_getDeviceCount),
        ANeuralNetworks_getDevice: req!(ANeuralNetworks_getDevice),
        ANeuralNetworksDevice_getName: req!(ANeuralNetworksDevice_getName),
        ANeuralNetworksDevice_getType: req!(ANeuralNetworksDevice_getType),
        ANeuralNetworksDevice_getVersion: req!(ANeuralNetworksDevice_getVersion),
        ANeuralNetworksDevice_getFeatureLevel: req!(ANeuralNetworksDevice_getFeatureLevel),
        ANeuralNetworksDevice_wait: opt!(ANeuralNetworksDevice_wait),
        ANeuralNetworks_getRuntimeFeatureLevel: opt!(ANeuralNetworks_getRuntimeFeatureLevel),
        ANeuralNetworksModel_create: req!(ANeuralNetworksModel_create),
        ANeuralNetworksModel_free: req!(ANeuralNetworksModel_free),
        ANeuralNetworksModel_finish: req!(ANeuralNetworksModel_finish),
        ANeuralNetworksModel_addOperand: req!(ANeuralNetworksModel_addOperand),
        ANeuralNetworksModel_setOperandValue: req!(ANeuralNetworksModel_setOperandValue),
        ANeuralNetworksModel_addOperation: req!(ANeuralNetworksModel_addOperation),
        ANeuralNetworksModel_identifyInputsAndOutputs: req!(
            ANeuralNetworksModel_identifyInputsAndOutputs
        ),
        ANeuralNetworksModel_relaxComputationFloat32toFloat16: opt!(
            ANeuralNetworksModel_relaxComputationFloat32toFloat16
        ),
        ANeuralNetworksModel_getSupportedOperationsForDevices: req!(
            ANeuralNetworksModel_getSupportedOperationsForDevices
        ),
        ANeuralNetworksCompilation_create: req!(ANeuralNetworksCompilation_create),
        ANeuralNetworksCompilation_createForDevices: req!(
            ANeuralNetworksCompilation_createForDevices
        ),
        ANeuralNetworksCompilation_free: req!(ANeuralNetworksCompilation_free),
        ANeuralNetworksCompilation_setPreference: req!(ANeuralNetworksCompilation_setPreference),
        ANeuralNetworksCompilation_setCaching: req!(ANeuralNetworksCompilation_setCaching),
        ANeuralNetworksCompilation_setPriority: opt!(ANeuralNetworksCompilation_setPriority),
        ANeuralNetworksCompilation_setTimeout: opt!(ANeuralNetworksCompilation_setTimeout),
        ANeuralNetworksCompilation_finish: req!(ANeuralNetworksCompilation_finish),
        ANeuralNetworksExecution_create: req!(ANeuralNetworksExecution_create),
        ANeuralNetworksExecution_free: req!(ANeuralNetworksExecution_free),
        ANeuralNetworksExecution_setInput: req!(ANeuralNetworksExecution_setInput),
        ANeuralNetworksExecution_setOutput: req!(ANeuralNetworksExecution_setOutput),
        ANeuralNetworksExecution_compute: req!(ANeuralNetworksExecution_compute),
        ANeuralNetworksExecution_startCompute: req!(ANeuralNetworksExecution_startCompute),
        ANeuralNetworksExecution_getOutputOperandRank: req!(
            ANeuralNetworksExecution_getOutputOperandRank
        ),
        ANeuralNetworksExecution_getOutputOperandDimensions: req!(
            ANeuralNetworksExecution_getOutputOperandDimensions
        ),
        ANeuralNetworksEvent_wait: req!(ANeuralNetworksEvent_wait),
        ANeuralNetworksEvent_free: req!(ANeuralNetworksEvent_free),
        _lib: lib,
    })
}
