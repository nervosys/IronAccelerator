//! Public FFI values pinned against Microsoft's headers.
//!
//! Only the crate's *public* header-derived items can be reached from here.
//! The private ones — vtable slot indices, `#[repr(C)]` layouts, IIDs, enum
//! and flag values — are pinned by `#[cfg(test)]` modules that sit beside the
//! code they check: `src/header_values/drv.rs` and
//! `src/header_values/compute.rs`.
//!
//! Source: `d3dcommon.h` from microsoft/DirectX-Headers (main), enum
//! `D3D_FEATURE_LEVEL`.

use ironaccelerator_dx12::drv;

#[test]
fn public_feature_levels_match_d3dcommon_h() {
    assert_eq!(drv::D3D_FEATURE_LEVEL_11_0, 0xb000);
    assert_eq!(drv::D3D_FEATURE_LEVEL_11_1, 0xb100);
    assert_eq!(drv::D3D_FEATURE_LEVEL_12_0, 0xc000);
    assert_eq!(drv::D3D_FEATURE_LEVEL_12_1, 0xc100);
    assert_eq!(drv::D3D_FEATURE_LEVEL_12_2, 0xc200);
}

/// Live cross-check: every enumerated adapter's reported feature level must be
/// one of the header's `D3D_FEATURE_LEVEL` values we asked about. A wrong
/// `D3D12_FEATURE_FEATURE_LEVELS` selector or struct layout would surface here
/// as garbage in `feature_level`.
#[test]
fn enumerated_feature_levels_are_header_values() {
    let adapters = drv::enumerate();
    if adapters.is_empty() {
        eprintln!("SKIPPED enumerated_feature_levels_are_header_values: no D3D12 adapter");
        return;
    }
    let known = [
        drv::D3D_FEATURE_LEVEL_11_0,
        drv::D3D_FEATURE_LEVEL_11_1,
        drv::D3D_FEATURE_LEVEL_12_0,
        drv::D3D_FEATURE_LEVEL_12_1,
        drv::D3D_FEATURE_LEVEL_12_2,
    ];
    for a in &adapters {
        assert!(
            known.contains(&a.feature_level),
            "adapter {} ({}) reported feature level {:#x}, not a requested D3D_FEATURE_LEVEL",
            a.ordinal,
            a.name,
            a.feature_level
        );
        if a.wave_ops {
            // Wave widths are powers of two with min <= max; a misaligned
            // OPTIONS1 struct would read neighbouring BOOLs here instead.
            assert!(a.wave_lane_count_min.is_power_of_two());
            assert!(a.wave_lane_count_max >= a.wave_lane_count_min);
        }
        eprintln!(
            "adapter {}: {} fl={:#x} wave={}..{} uma={}",
            a.ordinal, a.name, a.feature_level, a.wave_lane_count_min, a.wave_lane_count_max, a.uma
        );
    }
}
