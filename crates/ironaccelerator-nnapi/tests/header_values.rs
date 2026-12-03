//! Pins the NNAPI bindings to the NDK headers they were written from:
//! `android/NeuralNetworks.h` and `android/NeuralNetworksTypes.h` in NDK
//! r27c (27.2.12479018). Values were evaluated from the headers; a mismatch
//! here means a constant or layout drifted from the C ABI.

use core::mem::{align_of, offset_of, size_of};

use ironaccelerator_nnapi::sys::*;

#[test]
fn operand_type_layout_matches_the_c_struct() {
    // int32_t type; uint32_t dimensionCount; const uint32_t* dimensions;
    // float scale; int32_t zeroPoint;
    assert_eq!(offset_of!(ANeuralNetworksOperandType, type_), 0);
    assert_eq!(offset_of!(ANeuralNetworksOperandType, dimensionCount), 4);
    assert_eq!(offset_of!(ANeuralNetworksOperandType, dimensions), 8);
    let p = size_of::<*const u32>();
    assert_eq!(offset_of!(ANeuralNetworksOperandType, scale), 8 + p);
    assert_eq!(offset_of!(ANeuralNetworksOperandType, zeroPoint), 12 + p);
    assert_eq!(
        size_of::<ANeuralNetworksOperandType>(),
        if p == 8 { 24 } else { 20 }
    );
    assert_eq!(
        align_of::<ANeuralNetworksOperandType>(),
        align_of::<*const u32>()
    );
}

#[test]
fn size_constants() {
    assert_eq!(BYTE_SIZE_OF_CACHE_TOKEN, 32);
    assert_eq!(MAX_SIZE_OF_IMMEDIATELY_COPIED_VALUES, 128);
}

#[test]
fn result_codes() {
    for (c, v) in [
        (ResultCode::NoError, 0),
        (ResultCode::OutOfMemory, 1),
        (ResultCode::Incomplete, 2),
        (ResultCode::UnexpectedNull, 3),
        (ResultCode::BadData, 4),
        (ResultCode::OpFailed, 5),
        (ResultCode::BadState, 6),
        (ResultCode::Unmappable, 7),
        (ResultCode::OutputInsufficientSize, 8),
        (ResultCode::UnavailableDevice, 9),
        (ResultCode::MissedDeadlineTransient, 10),
        (ResultCode::MissedDeadlinePersistent, 11),
        (ResultCode::ResourceExhaustedTransient, 12),
        (ResultCode::ResourceExhaustedPersistent, 13),
        (ResultCode::DeadObject, 14),
    ] {
        assert_eq!(c.raw(), v, "{c:?}");
    }
}

#[test]
fn operand_codes() {
    for (c, v) in [
        (OperandCode::Float32, 0),
        (OperandCode::Int32, 1),
        (OperandCode::Uint32, 2),
        (OperandCode::TensorFloat32, 3),
        (OperandCode::TensorInt32, 4),
        (OperandCode::TensorQuant8Asymm, 5),
        (OperandCode::Bool, 6),
        (OperandCode::TensorQuant16Symm, 7),
        (OperandCode::TensorFloat16, 8),
        (OperandCode::TensorBool8, 9),
        (OperandCode::Float16, 10),
        (OperandCode::TensorQuant8SymmPerChannel, 11),
        (OperandCode::TensorQuant16Asymm, 12),
        (OperandCode::TensorQuant8Symm, 13),
        (OperandCode::TensorQuant8AsymmSigned, 14),
        (OperandCode::Model, 15),
    ] {
        assert_eq!(c.raw(), v, "{c:?}");
    }
}

#[test]
fn every_operation_code() {
    use OperationCode as O;
    let all = [
        (O::Add, 0),
        (O::AveragePool2d, 1),
        (O::Concatenation, 2),
        (O::Conv2d, 3),
        (O::DepthwiseConv2d, 4),
        (O::DepthToSpace, 5),
        (O::Dequantize, 6),
        (O::EmbeddingLookup, 7),
        (O::Floor, 8),
        (O::FullyConnected, 9),
        (O::HashtableLookup, 10),
        (O::L2Normalization, 11),
        (O::L2Pool2d, 12),
        (O::LocalResponseNormalization, 13),
        (O::Logistic, 14),
        (O::LshProjection, 15),
        (O::Lstm, 16),
        (O::MaxPool2d, 17),
        (O::Mul, 18),
        (O::Relu, 19),
        (O::Relu1, 20),
        (O::Relu6, 21),
        (O::Reshape, 22),
        (O::ResizeBilinear, 23),
        (O::Rnn, 24),
        (O::Softmax, 25),
        (O::SpaceToDepth, 26),
        (O::Svdf, 27),
        (O::Tanh, 28),
        (O::BatchToSpaceNd, 29),
        (O::Div, 30),
        (O::Mean, 31),
        (O::Pad, 32),
        (O::SpaceToBatchNd, 33),
        (O::Squeeze, 34),
        (O::StridedSlice, 35),
        (O::Sub, 36),
        (O::Transpose, 37),
        (O::Abs, 38),
        (O::Argmax, 39),
        (O::Argmin, 40),
        (O::AxisAlignedBboxTransform, 41),
        (O::BidirectionalSequenceLstm, 42),
        (O::BidirectionalSequenceRnn, 43),
        (O::BoxWithNmsLimit, 44),
        (O::Cast, 45),
        (O::ChannelShuffle, 46),
        (O::DetectionPostprocessing, 47),
        (O::Equal, 48),
        (O::Exp, 49),
        (O::ExpandDims, 50),
        (O::Gather, 51),
        (O::GenerateProposals, 52),
        (O::Greater, 53),
        (O::GreaterEqual, 54),
        (O::GroupedConv2d, 55),
        (O::HeatmapMaxKeypoint, 56),
        (O::InstanceNormalization, 57),
        (O::Less, 58),
        (O::LessEqual, 59),
        (O::Log, 60),
        (O::LogicalAnd, 61),
        (O::LogicalNot, 62),
        (O::LogicalOr, 63),
        (O::LogSoftmax, 64),
        (O::Maximum, 65),
        (O::Minimum, 66),
        (O::Neg, 67),
        (O::NotEqual, 68),
        (O::PadV2, 69),
        (O::Pow, 70),
        (O::Prelu, 71),
        (O::Quantize, 72),
        (O::Quantized16bitLstm, 73),
        (O::RandomMultinomial, 74),
        (O::ReduceAll, 75),
        (O::ReduceAny, 76),
        (O::ReduceMax, 77),
        (O::ReduceMin, 78),
        (O::ReduceProd, 79),
        (O::ReduceSum, 80),
        (O::RoiAlign, 81),
        (O::RoiPooling, 82),
        (O::Rsqrt, 83),
        (O::Select, 84),
        (O::Sin, 85),
        (O::Slice, 86),
        (O::Split, 87),
        (O::Sqrt, 88),
        (O::Tile, 89),
        (O::TopkV2, 90),
        (O::TransposeConv2d, 91),
        (O::UnidirectionalSequenceLstm, 92),
        (O::UnidirectionalSequenceRnn, 93),
        (O::ResizeNearestNeighbor, 94),
        (O::QuantizedLstm, 95),
        (O::If, 96),
        (O::While, 97),
        (O::Elu, 98),
        (O::HardSwish, 99),
        (O::Fill, 100),
        (O::Rank, 101),
        (O::BatchMatmul, 102),
        (O::Pack, 103),
        (O::MirrorPad, 104),
        (O::Reverse, 105),
    ];
    assert_eq!(all.len(), 106, "NDK r27c defines 106 operation codes");
    for (c, v) in all {
        assert_eq!(c.raw(), v, "{c:?}");
    }
}

#[test]
fn small_enums() {
    assert_eq!(FuseCode::None.raw(), 0);
    assert_eq!(FuseCode::Relu.raw(), 1);
    assert_eq!(FuseCode::Relu1.raw(), 2);
    assert_eq!(FuseCode::Relu6.raw(), 3);
    assert_eq!(PreferenceCode::LowPower.raw(), 0);
    assert_eq!(PreferenceCode::FastSingleAnswer.raw(), 1);
    assert_eq!(PreferenceCode::SustainedSpeed.raw(), 2);
    assert_eq!(PriorityCode::Low.raw(), 90);
    assert_eq!(PriorityCode::Medium.raw(), 100);
    assert_eq!(PriorityCode::High.raw(), 110);
    assert_eq!(DeviceTypeCode::Unknown.raw(), 0);
    assert_eq!(DeviceTypeCode::Other.raw(), 1);
    assert_eq!(DeviceTypeCode::Cpu.raw(), 2);
    assert_eq!(DeviceTypeCode::Gpu.raw(), 3);
    assert_eq!(DeviceTypeCode::Accelerator.raw(), 4);
}

#[test]
fn feature_levels() {
    use feature_level::*;
    assert_eq!(
        [LEVEL_1, LEVEL_2, LEVEL_3, LEVEL_4, LEVEL_5, LEVEL_6, LEVEL_7, LEVEL_8],
        [27, 28, 29, 30, 31, 1000006, 1000007, 1000008]
    );
}

#[test]
fn unknown_codes_are_representable() {
    let c = ResultCode::from_raw(999);
    assert_eq!(c.name(), None);
    assert_eq!(format!("{c:?}"), "ResultCode(999)");
}
