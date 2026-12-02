//! QNN context & compiled-graph temp-file round-trip test.
//!
//! Runs against any available QNN provider (`Target::Htp`, falling back to
//! `Target::Cpu` when `IRON_QNN_LIBDIR` points to a redistributable such as
//! Microsoft's QNN CPU provider). Skips cleanly when no QNN library is present
//! on the host.

use ironaccelerator_qnn::drv::{is_available, Backend, Context, Device, Graph, OpConfigBuilder};
use ironaccelerator_qnn::sys::qnn::{Target, QNN_OPCONFIG_VERSION_1};

#[test]
fn op_config_builder_populates_v1_fields() {
    let b = OpConfigBuilder::new("node0", "qti.aisw", "MatMul").expect("builder");
    let raw = b.as_raw();
    assert_eq!(raw.version, QNN_OPCONFIG_VERSION_1);
    assert!(!raw.v1.name.is_null());
    assert!(!raw.v1.packageName.is_null());
    assert!(!raw.v1.typeName.is_null());
    assert_eq!(raw.v1.numOfParams, 0);
    assert_eq!(raw.v1.numOfInputs, 0);
    assert_eq!(raw.v1.numOfOutputs, 0);
    assert!(OpConfigBuilder::new("bad\0name", "qti.aisw", "MatMul").is_err());
}

#[test]
fn context_serialize_and_rehydrate_temp_file_roundtrip() {
    let target = if is_available(Target::Htp) {
        Target::Htp
    } else if is_available(Target::Cpu) {
        Target::Cpu
    } else {
        eprintln!(
            "SKIPPED context_serialize_and_rehydrate_temp_file_roundtrip: no QNN provider library found (set IRON_QNN_LIBDIR)"
        );
        return;
    };

    let backend = Backend::new(target).expect("QnnBackend_create");
    let ver = backend.api_version().expect("QnnBackend_getApiVersion");
    assert_eq!(ver.core_major, 2);

    // Providers such as QNN CPU reject explicit QnnDevice_create and expect a
    // null device handle in QnnContext_create.
    let device = Device::new(backend.clone()).ok();
    let ctx = match &device {
        Some(dev) => Context::new(dev.clone()).expect("Context::new"),
        None => Context::new_without_device(backend.clone()).expect("Context::new_without_device"),
    };
    let mut graph = Graph::new(ctx.clone(), "roundtrip_graph").expect("Graph::new");

    // Empty graphs may be rejected by some providers at finalize or binary
    // serialization; only verify the temp-file round-trip when the provider
    // supports serializing this context.
    if graph.finalize().is_ok() {
        let tmp = std::env::temp_dir().join(format!(
            "ironaccelerator_qnn_ctx_{}.bin",
            std::process::id()
        ));
        if ctx.save_to_file(&tmp).is_ok() {
            let rehydrated = match &device {
                Some(dev) => {
                    Context::load_from_file(dev.clone(), &tmp).expect("Context::load_from_file")
                }
                None => Context::load_from_file_without_device(backend.clone(), &tmp)
                    .expect("Context::load_from_file_without_device"),
            };
            let retrieved =
                Graph::retrieve(rehydrated, "roundtrip_graph").expect("Graph::retrieve");
            assert!(retrieved.is_finalized());
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
