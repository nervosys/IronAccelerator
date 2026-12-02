//! Safe QNN driver layer. Opens a backend library, creates a context, and
//! exposes graph construction + execute in an API that mirrors the CUDA/ROCm
//! `drv` modules.
//!
//! The layer is intentionally narrow. QNN's full op set is enormous; rather
//! than wrapping every operator as a typed Rust builder, we treat `OpConfig`
//! and `Tensor` as opaque byte buffers that the caller constructs from the
//! SDK headers. IronAccelerator's planner builds them via a small set of
//! helper builders (GEMM, softmax, layernorm, MHA) that layer on top.

use iron_qnn_sys::qnn as sys;
use iron_qnn_sys::qnn::{
    QnnInterfaceV2, Qnn_BackendHandle_t, Qnn_ContextBinarySize_t, Qnn_ContextHandle_t,
    Qnn_DeviceHandle_t, Qnn_ErrorHandle_t, Qnn_GraphHandle_t, Target, QNN_GET_ERROR_CODE,
    QNN_SUCCESS,
};
use iron_qnn_sys::LoadError;
use std::ffi::{c_void, CString};
use std::sync::Arc;

// ── Errors ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
/// Errors from the safe QNN driver layer.
pub enum Error {
    /// The QNN library for the requested target could not be loaded.
    NotAvailable {
        /// QNN target that failed to load.
        target: Target,
        /// Loader error text.
        detail: String,
    },
    /// A QNN SDK call returned a non-success error handle.
    Call {
        /// Name of the QNN interface call that failed.
        op: &'static str,
        /// Raw `Qnn_ErrorHandle_t` returned by the call.
        code: Qnn_ErrorHandle_t,
    },
    /// A caller-side precondition was violated before any QNN call.
    Precondition {
        /// Name of the operation that was rejected.
        op: &'static str,
        /// Human-readable reason.
        msg: String,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAvailable { target, detail } => {
                write!(f, "QNN {target:?} not available: {detail}")
            }
            Self::Call { op, code } => write!(f, "{op}: QNN error 0x{code:x}"),
            Self::Precondition { op, msg } => write!(f, "{op}: {msg}"),
        }
    }
}
impl std::error::Error for Error {}

impl Error {
    /// Numeric code: -1 unavailable, -2 precondition, otherwise the `Qnn_ErrorHandle_t` value.
    pub fn numeric(&self) -> i64 {
        match self {
            Self::NotAvailable { .. } => -1,
            Self::Call { code, .. } => *code as i64,
            Self::Precondition { .. } => -2,
        }
    }
}

impl From<&LoadError> for Error {
    fn from(e: &LoadError) -> Self {
        Error::NotAvailable {
            target: Target::Htp,
            detail: format!("{e}"),
        }
    }
}

impl From<Error> for ironaccelerator_core::Error {
    fn from(e: Error) -> Self {
        ironaccelerator_core::Error::Backend {
            backend: ironaccelerator_core::BackendKind::QualcommNpu,
            code: e.numeric(),
        }
    }
}

/// Result alias for QNN driver operations.
pub type Result<T> = std::result::Result<T, Error>;

fn iface(target: Target) -> Result<&'static QnnInterfaceV2> {
    sys::fns(target)
        .map(|f| f.iface)
        .map_err(|e| Error::NotAvailable {
            target,
            detail: format!("{e}"),
        })
}

/// Success is judged on the 16-bit code (`QNN_GET_ERROR_CODE`); the
/// handle's high bits are reserved for the SDK's internal tracking.
#[inline]
fn check(op: &'static str, code: Qnn_ErrorHandle_t) -> Result<()> {
    if QNN_GET_ERROR_CODE(code) == QNN_SUCCESS {
        Ok(())
    } else {
        Err(Error::Call { op, code })
    }
}

/// A function-table slot, or `NotAvailable` when the backend left it NULL.
#[inline]
fn slot<F>(target: Target, f: Option<F>, op: &'static str) -> Result<F> {
    f.ok_or_else(|| Error::NotAvailable {
        target,
        detail: format!("backend does not implement {op}"),
    })
}

// ── Backend ─────────────────────────────────────────────────────────────────

/// Handle to a loaded QNN backend (HTP, GPU, CPU, …). One per target per
/// process is enough; the safe wrapper caches them.
pub struct Backend {
    target: Target,
    handle: Qnn_BackendHandle_t,
}

unsafe impl Send for Backend {}
unsafe impl Sync for Backend {}

impl Backend {
    /// Creates a backend for `target` via `QnnBackend_create`.
    pub fn new(target: Target) -> Result<Arc<Self>> {
        let i = iface(target)?;
        let mut h: Qnn_BackendHandle_t = std::ptr::null_mut();
        unsafe {
            check(
                "QnnBackend_create",
                slot(target, i.backend_create, "QnnBackend_create")?(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut h,
                ),
            )?;
        }
        Ok(Arc::new(Self { target, handle: h }))
    }

    #[inline]
    /// Returns the target this backend was created for.
    pub fn target(&self) -> Target {
        self.target
    }
    #[inline]
    /// Returns the raw `Qnn_BackendHandle_t`.
    pub fn raw(&self) -> Qnn_BackendHandle_t {
        self.handle
    }

    /// Queries the API version via `QnnBackend_getApiVersion`.
    pub fn api_version(&self) -> Result<sys::QnnApiVersion> {
        let i = iface(self.target)?;
        let mut v = sys::QnnApiVersion {
            core_major: 0,
            core_minor: 0,
            core_patch: 0,
            backend_major: 0,
            backend_minor: 0,
            backend_patch: 0,
        };
        unsafe {
            check(
                "QnnBackend_getApiVersion",
                slot(
                    self.target,
                    i.backend_getApiVersion,
                    "QnnBackend_getApiVersion",
                )?(&mut v),
            )?;
        }
        Ok(v)
    }

    /// Returns the provider name reported by the loaded QNN library.
    pub fn provider_name(&self) -> Result<String> {
        Ok(sys::fns(self.target)
            .map_err(|e| Error::NotAvailable {
                target: self.target,
                detail: format!("{e}"),
            })?
            .provider_name
            .clone())
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        if let Ok(i) = iface(self.target) {
            if let Some(free) = i.backend_free {
                unsafe {
                    let _ = free(self.handle);
                }
            }
        }
    }
}

// ── Device ──────────────────────────────────────────────────────────────────

/// A QNN device bound to a [`Backend`], created via `QnnDevice_create`.
pub struct Device {
    backend: Arc<Backend>,
    handle: Qnn_DeviceHandle_t,
}

unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl Device {
    /// Creates a device on `backend` via `QnnDevice_create`.
    pub fn new(backend: Arc<Backend>) -> Result<Arc<Self>> {
        let i = iface(backend.target)?;
        let mut h: Qnn_DeviceHandle_t = std::ptr::null_mut();
        unsafe {
            check(
                "QnnDevice_create",
                slot(backend.target, i.device_create, "QnnDevice_create")?(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut h,
                ),
            )?;
        }
        Ok(Arc::new(Self { backend, handle: h }))
    }

    #[inline]
    /// Returns the backend this device belongs to.
    pub fn backend(&self) -> &Arc<Backend> {
        &self.backend
    }
    #[inline]
    /// Returns the raw `Qnn_DeviceHandle_t`.
    pub fn raw(&self) -> Qnn_DeviceHandle_t {
        self.handle
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if let Ok(i) = iface(self.backend.target) {
            if let Some(free) = i.device_free {
                unsafe {
                    let _ = free(self.handle);
                }
            }
        }
    }
}

// ── Context ─────────────────────────────────────────────────────────────────

/// A QNN context created via `QnnContext_create` (with or without an explicit
/// [`Device`]; providers such as QNN CPU require a null device handle).
pub struct Context {
    backend: Arc<Backend>,
    device: Option<Arc<Device>>,
    handle: Qnn_ContextHandle_t,
}

unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    /// Creates an empty context on `device` via `QnnContext_create`.
    pub fn new(device: Arc<Device>) -> Result<Arc<Self>> {
        let backend = device.backend.clone();
        Self::create_inner(backend, Some(device))
    }

    /// Creates an empty context on `backend` passing a null `Qnn_DeviceHandle_t`.
    /// Required for providers (such as the QNN CPU backend) that report explicit
    /// `QnnDevice_create` as unsupported.
    pub fn new_without_device(backend: Arc<Backend>) -> Result<Arc<Self>> {
        Self::create_inner(backend, None)
    }

    fn create_inner(backend: Arc<Backend>, device: Option<Arc<Device>>) -> Result<Arc<Self>> {
        let i = iface(backend.target)?;
        let dev_handle = device
            .as_ref()
            .map(|d| d.handle)
            .unwrap_or(std::ptr::null_mut());
        let mut h: Qnn_ContextHandle_t = std::ptr::null_mut();
        unsafe {
            check(
                "QnnContext_create",
                slot(backend.target, i.context_create, "QnnContext_create")?(
                    backend.handle,
                    dev_handle,
                    std::ptr::null(),
                    &mut h,
                ),
            )?;
        }
        Ok(Arc::new(Self {
            backend,
            device,
            handle: h,
        }))
    }

    /// Rehydrate a context from a serialized binary blob (`.bin` produced by
    /// a prior `context_getBinary`).
    pub fn from_binary(device: Arc<Device>, blob: &[u8]) -> Result<Arc<Self>> {
        let backend = device.backend.clone();
        Self::from_binary_inner(backend, Some(device), blob)
    }

    /// Rehydrate a context from a serialized binary blob without an explicit
    /// [`Device`] handle (passing `NULL` for `deviceHandle`).
    pub fn from_binary_without_device(backend: Arc<Backend>, blob: &[u8]) -> Result<Arc<Self>> {
        Self::from_binary_inner(backend, None, blob)
    }

    fn from_binary_inner(
        backend: Arc<Backend>,
        device: Option<Arc<Device>>,
        blob: &[u8],
    ) -> Result<Arc<Self>> {
        let i = iface(backend.target)?;
        let dev_handle = device
            .as_ref()
            .map(|d| d.handle)
            .unwrap_or(std::ptr::null_mut());
        let mut h: Qnn_ContextHandle_t = std::ptr::null_mut();
        unsafe {
            check(
                "QnnContext_createFromBinary",
                slot(
                    backend.target,
                    i.context_createFromBinary,
                    "QnnContext_createFromBinary",
                )?(
                    backend.handle,
                    dev_handle,
                    std::ptr::null(),
                    blob.as_ptr() as *const c_void,
                    blob.len() as Qnn_ContextBinarySize_t,
                    &mut h,
                    std::ptr::null_mut(),
                ),
            )?;
        }
        Ok(Arc::new(Self {
            backend,
            device,
            handle: h,
        }))
    }

    /// Serialize this context to bytes for later rehydration.
    pub fn to_binary(&self) -> Result<Vec<u8>> {
        let target = self.backend.target;
        let i = iface(target)?;
        let mut size: Qnn_ContextBinarySize_t = 0;
        unsafe {
            check(
                "QnnContext_getBinarySize",
                slot(target, i.context_getBinarySize, "QnnContext_getBinarySize")?(
                    self.handle,
                    &mut size,
                ),
            )?;
        }
        let len = usize::try_from(size).map_err(|_| Error::Precondition {
            op: "Context::to_binary",
            msg: format!("context binary of {size} bytes exceeds the address space"),
        })?;
        let mut buf = vec![0u8; len];
        let mut written: Qnn_ContextBinarySize_t = 0;
        unsafe {
            check(
                "QnnContext_getBinary",
                slot(target, i.context_getBinary, "QnnContext_getBinary")?(
                    self.handle,
                    buf.as_mut_ptr() as *mut c_void,
                    size,
                    &mut written,
                ),
            )?;
        }
        buf.truncate(usize::try_from(written).unwrap_or(len));
        Ok(buf)
    }

    /// Serialize this context and write the binary blob to `path`.
    pub fn save_to_file(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let bytes = self.to_binary()?;
        std::fs::write(path.as_ref(), bytes).map_err(|e| Error::Precondition {
            op: "Context::save_to_file",
            msg: format!("write failed: {e}"),
        })
    }

    /// Read a serialized context binary from `path` and rehydrate it on `device`.
    pub fn load_from_file(
        device: Arc<Device>,
        path: impl AsRef<std::path::Path>,
    ) -> Result<Arc<Self>> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| Error::Precondition {
            op: "Context::load_from_file",
            msg: format!("read failed: {e}"),
        })?;
        Self::from_binary(device, &bytes)
    }

    /// Read a serialized context binary from `path` and rehydrate it on `backend`
    /// without an explicit [`Device`].
    pub fn load_from_file_without_device(
        backend: Arc<Backend>,
        path: impl AsRef<std::path::Path>,
    ) -> Result<Arc<Self>> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| Error::Precondition {
            op: "Context::load_from_file_without_device",
            msg: format!("read failed: {e}"),
        })?;
        Self::from_binary_without_device(backend, &bytes)
    }

    #[inline]
    /// Returns the backend this context belongs to.
    pub fn backend(&self) -> &Arc<Backend> {
        &self.backend
    }
    #[inline]
    /// Returns the device this context was created on, if any.
    pub fn device(&self) -> Option<&Arc<Device>> {
        self.device.as_ref()
    }
    #[inline]
    /// Returns the raw `Qnn_ContextHandle_t`.
    pub fn raw(&self) -> Qnn_ContextHandle_t {
        self.handle
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if let Ok(i) = iface(self.backend.target) {
            if let Some(free) = i.context_free {
                unsafe {
                    let _ = free(self.handle, std::ptr::null_mut());
                }
            }
        }
    }
}

// ── Graph ───────────────────────────────────────────────────────────────────

/// A QNN graph built inside a [`Context`].
pub struct Graph {
    context: Arc<Context>,
    handle: Qnn_GraphHandle_t,
    finalized: bool,
}

unsafe impl Send for Graph {}
unsafe impl Sync for Graph {}

impl Graph {
    /// Creates a named graph in `context` via `QnnGraph_create`.
    pub fn new(context: Arc<Context>, name: &str) -> Result<Self> {
        let i = iface(context.backend.target)?;
        let cname = CString::new(name).map_err(|_| Error::Precondition {
            op: "Graph::new",
            msg: "name contains NUL".into(),
        })?;
        let mut h: Qnn_GraphHandle_t = std::ptr::null_mut();
        unsafe {
            check(
                "QnnGraph_create",
                slot(context.backend.target, i.graph_create, "QnnGraph_create")?(
                    context.handle,
                    cname.as_ptr(),
                    std::ptr::null(),
                    &mut h,
                ),
            )?;
        }
        Ok(Self {
            context,
            handle: h,
            finalized: false,
        })
    }

    /// Retrieves a finalized graph by `name` from a rehydrated binary
    /// [`Context`] via `QnnGraph_retrieve`.
    pub fn retrieve(context: Arc<Context>, name: &str) -> Result<Self> {
        let i = iface(context.backend.target)?;
        let cname = CString::new(name).map_err(|_| Error::Precondition {
            op: "Graph::retrieve",
            msg: "name contains NUL".into(),
        })?;
        let mut h: Qnn_GraphHandle_t = std::ptr::null_mut();
        unsafe {
            check(
                "QnnGraph_retrieve",
                slot(
                    context.backend.target,
                    i.graph_retrieve,
                    "QnnGraph_retrieve",
                )?(context.handle, cname.as_ptr(), &mut h),
            )?;
        }
        Ok(Self {
            context,
            handle: h,
            finalized: true,
        })
    }

    /// Add a node built by the caller. `op_config` must point to a
    /// fully-populated `Qnn_OpConfig_t`; it is read and passed **by value**
    /// to `QnnGraph_addNode`, as the header declares.
    ///
    /// # Safety
    /// `op_config` must be valid for reads, and the caller vouches for the
    /// lifetimes of the names, params and tensors it references.
    pub unsafe fn add_node_raw(&mut self, op_config: *const sys::QnnOpConfig) -> Result<()> {
        if self.finalized {
            return Err(Error::Precondition {
                op: "Graph::add_node_raw",
                msg: "graph already finalized".into(),
            });
        }
        let target = self.context.backend.target;
        let i = iface(target)?;
        let add = slot(target, i.graph_addNode, "QnnGraph_addNode")?;
        unsafe { check("QnnGraph_addNode", add(self.handle, *op_config)) }
    }

    /// Finalizes the graph via `QnnGraph_finalize`. No-op if already finalized.
    pub fn finalize(&mut self) -> Result<()> {
        if self.finalized {
            return Ok(());
        }
        let i = iface(self.context.backend.target)?;
        unsafe {
            check(
                "QnnGraph_finalize",
                slot(
                    self.context.backend.target,
                    i.graph_finalize,
                    "QnnGraph_finalize",
                )?(self.handle, std::ptr::null_mut(), std::ptr::null_mut()),
            )?;
        }
        self.finalized = true;
        Ok(())
    }

    /// Execute with caller-built tensor arrays. See `add_node_raw` safety
    /// notes — the tensor pointers must be correctly laid out.
    ///
    /// # Safety
    /// Inputs/outputs must point to properly constructed `Qnn_Tensor_t`
    /// buffers with host/device memory that outlives the call.
    pub unsafe fn execute_raw(
        &self,
        inputs: *const sys::QnnTensor,
        n_in: u32,
        outputs: *mut sys::QnnTensor,
        n_out: u32,
    ) -> Result<()> {
        if !self.finalized {
            return Err(Error::Precondition {
                op: "Graph::execute_raw",
                msg: "graph not finalized".into(),
            });
        }
        let i = iface(self.context.backend.target)?;
        unsafe {
            check(
                "QnnGraph_execute",
                slot(
                    self.context.backend.target,
                    i.graph_execute,
                    "QnnGraph_execute",
                )?(
                    self.handle,
                    inputs,
                    n_in,
                    outputs,
                    n_out,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
            )
        }
    }

    #[inline]
    /// Returns the context that owns this graph.
    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }
    #[inline]
    /// Returns the raw `Qnn_GraphHandle_t`.
    pub fn raw(&self) -> Qnn_GraphHandle_t {
        self.handle
    }
    #[inline]
    /// Returns `true` once [`Graph::finalize`] has succeeded.
    pub fn is_finalized(&self) -> bool {
        self.finalized
    }
}

// ── OpConfig builder ───────────────────────────────────────────────────────

/// Owned helper that keeps the NUL-terminated operator strings alive while
/// building a [`sys::QnnOpConfig`] suitable for [`Graph::add_node_raw`].
pub struct OpConfigBuilder {
    name: CString,
    package_name: CString,
    type_name: CString,
    params: *mut c_void,
    num_params: u32,
    inputs: *mut sys::QnnTensor,
    num_inputs: u32,
    outputs: *mut sys::QnnTensor,
    num_outputs: u32,
}

impl OpConfigBuilder {
    /// Start an op config with node `name`, QNN `package_name` (e.g.
    /// `"qti.aisw"`), and operator `type_name` (e.g. `"MatMul"`).
    pub fn new(name: &str, package_name: &str, type_name: &str) -> Result<Self> {
        let to_c = |s: &str, field: &'static str| {
            CString::new(s).map_err(|_| Error::Precondition {
                op: field,
                msg: "string contains NUL".into(),
            })
        };
        Ok(Self {
            name: to_c(name, "OpConfigBuilder::name")?,
            package_name: to_c(package_name, "OpConfigBuilder::package_name")?,
            type_name: to_c(type_name, "OpConfigBuilder::type_name")?,
            params: std::ptr::null_mut(),
            num_params: 0,
            inputs: std::ptr::null_mut(),
            num_inputs: 0,
            outputs: std::ptr::null_mut(),
            num_outputs: 0,
        })
    }

    /// Attach raw `Qnn_Param_t` array pointers.
    ///
    /// # Safety
    /// `params` must remain valid for `num_params` elements until after the
    /// resulting `QnnOpConfig` is passed to `QnnGraph_addNode`.
    pub unsafe fn with_params_raw(mut self, params: *mut c_void, num_params: u32) -> Self {
        self.params = params;
        self.num_params = num_params;
        self
    }

    /// Attach raw input `Qnn_Tensor_t` array pointers.
    ///
    /// # Safety
    /// `inputs` must remain valid for `num_inputs` elements until after
    /// `QnnGraph_addNode`.
    pub unsafe fn with_inputs_raw(mut self, inputs: *mut sys::QnnTensor, num_inputs: u32) -> Self {
        self.inputs = inputs;
        self.num_inputs = num_inputs;
        self
    }

    /// Attach raw output `Qnn_Tensor_t` array pointers.
    ///
    /// # Safety
    /// `outputs` must remain valid for `num_outputs` elements until after
    /// `QnnGraph_addNode`.
    pub unsafe fn with_outputs_raw(
        mut self,
        outputs: *mut sys::QnnTensor,
        num_outputs: u32,
    ) -> Self {
        self.outputs = outputs;
        self.num_outputs = num_outputs;
        self
    }

    /// Produce the C-ABI [`sys::QnnOpConfig`] borrowing this builder's strings.
    pub fn as_raw(&self) -> sys::QnnOpConfig {
        sys::QnnOpConfig {
            version: sys::QNN_OPCONFIG_VERSION_1,
            v1: sys::QnnOpConfigV1 {
                name: self.name.as_ptr(),
                packageName: self.package_name.as_ptr(),
                typeName: self.type_name.as_ptr(),
                numOfParams: self.num_params,
                params: self.params,
                numOfInputs: self.num_inputs,
                inputTensors: self.inputs,
                numOfOutputs: self.num_outputs,
                outputTensors: self.outputs,
            },
        }
    }
}

// ── availability ────────────────────────────────────────────────────────────

/// Returns `true` if the QNN library for `target` loads.
pub fn is_available(target: Target) -> bool {
    sys::is_available(target)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn availability_does_not_panic() {
        let _ = is_available(Target::Htp);
        let _ = is_available(Target::Cpu);
    }
}
