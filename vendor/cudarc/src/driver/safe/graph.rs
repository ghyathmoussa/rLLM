use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::driver::{result, sys};

use super::{CudaStream, DeviceRepr, DriverError};

/// Address-stable heap allocation holding a deep copy of a host-to-device
/// memcpy source captured during CUDA stream capture.
pub(crate) struct OwnedHostBuffer {
    bytes: Box<[MaybeUninit<u8>]>,
}

impl OwnedHostBuffer {
    /// Deep-copy the raw byte representation of `src` into an owned,
    /// address-stable heap allocation.
    pub(crate) fn copy_from_slice<T: DeviceRepr>(src: &[T]) -> Self {
        let byte_len = std::mem::size_of_val(src);
        let mut buf = Vec::<MaybeUninit<u8>>::with_capacity(byte_len);
        // SAFETY: `src` is a valid, readable slice spanning `byte_len` bytes,
        // and `buf` is a freshly allocated, non-overlapping buffer of capacity
        // `byte_len`. Copying raw bytes into `MaybeUninit<u8>` is sound even
        // if `T` contains padding bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr() as *const MaybeUninit<u8>,
                buf.as_mut_ptr(),
                byte_len,
            );
            buf.set_len(byte_len);
        }
        Self {
            bytes: buf.into_boxed_slice(),
        }
    }

    pub(crate) fn as_slice(&self) -> &[MaybeUninit<u8>] {
        &self.bytes
    }
}

static ACTIVE_CAPTURES: AtomicUsize = AtomicUsize::new(0);
static CAPTURED_HOST_SOURCES: OnceLock<Mutex<HashMap<usize, Vec<OwnedHostBuffer>>>> =
    OnceLock::new();

fn captured_host_sources() -> &'static Mutex<HashMap<usize, Vec<OwnedHostBuffer>>> {
    CAPTURED_HOST_SOURCES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn begin_capture_tracking(cu_stream: sys::CUstream) {
    let mut map = captured_host_sources()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let existed = map.insert(cu_stream as usize, Vec::new()).is_some();
    if !existed {
        ACTIVE_CAPTURES.fetch_add(1, Ordering::Release);
    }
}

fn take_captured_host_sources(cu_stream: sys::CUstream) -> Vec<OwnedHostBuffer> {
    if ACTIVE_CAPTURES.load(Ordering::Acquire) == 0 || cu_stream.is_null() {
        return Vec::new();
    }
    let mut map = captured_host_sources()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    match map.remove(&(cu_stream as usize)) {
        Some(sources) => {
            ACTIVE_CAPTURES.fetch_sub(1, Ordering::Release);
            sources
        }
        None => Vec::new(),
    }
}

pub(crate) fn clear_captured_host_sources(cu_stream: sys::CUstream) {
    let _ = take_captured_host_sources(cu_stream);
}

pub(crate) fn is_capturing_stream(cu_stream: sys::CUstream) -> bool {
    if ACTIVE_CAPTURES.load(Ordering::Acquire) == 0 || cu_stream.is_null() {
        return false;
    }
    let tracked = {
        let map = captured_host_sources()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.contains_key(&(cu_stream as usize))
    };
    if !tracked {
        return false;
    }
    // SAFETY: Caller has bound the owning context to the current thread and
    // `cu_stream` is a live non-null stream handle.
    matches!(
        unsafe { result::stream::is_capturing(cu_stream) },
        Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE)
    )
}

pub(crate) fn push_captured_host_source(cu_stream: sys::CUstream, buf: OwnedHostBuffer) {
    let mut map = captured_host_sources()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(sources) = map.get_mut(&(cu_stream as usize)) {
        sources.push(buf);
    }
}

/// Represents a replay-able Cuda Graph. Create with [CudaStream::begin_capture()] and [CudaStream::end_capture()].
///
/// Once created you can replay with [CudaGraph::launch()].
///
/// # On Thread safety
///
/// This object is **NOT** thread safe.
///
/// From official docs:
///
/// > Graph objects (cudaGraph_t, CUgraph) are not internally synchronized and must not be accessed concurrently from multiple threads. API calls accessing the same graph object must be serialized externally.
/// >
/// > Note that this includes APIs which may appear to be read-only, such as cudaGraphClone() (cuGraphClone()) and cudaGraphInstantiate() (cuGraphInstantiate()). No API or pair of APIs is guaranteed to be safe to call on the same graph object from two different threads without serialization.
///
/// <https://docs.nvidia.com/cuda/cuda-driver-api/graphs-thread-safety.html#graphs-thread-safety>
pub struct CudaGraph {
    cu_graph: sys::CUgraph,
    cu_graph_exec: sys::CUgraphExec,
    stream: Arc<CudaStream>,
    /// Owned, address-stable host source buffers for `memcpy_htod` nodes
    /// captured into this graph. Dropped automatically after `Drop::drop`
    /// destroys `cu_graph_exec` and `cu_graph`.
    owned_host_sources: Vec<OwnedHostBuffer>,
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        let ctx = &self.stream.ctx;
        ctx.record_err(ctx.bind_to_thread());

        let cu_graph_exec = std::mem::replace(&mut self.cu_graph_exec, std::ptr::null_mut());
        if !cu_graph_exec.is_null() {
            ctx.record_err(unsafe { result::graph::exec_destroy(cu_graph_exec) });
        }

        let cu_graph = std::mem::replace(&mut self.cu_graph, std::ptr::null_mut());
        if !cu_graph.is_null() {
            ctx.record_err(unsafe { result::graph::destroy(cu_graph) });
        }
    }
}

impl CudaStream {
    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g767167da0bbf07157dc20b6c258a2143)
    pub fn begin_capture(&self, mode: sys::CUstreamCaptureMode) -> Result<(), DriverError> {
        self.ctx.bind_to_thread()?;
        clear_captured_host_sources(self.cu_stream);
        unsafe { result::stream::begin_capture(self.cu_stream, mode) }?;
        begin_capture_tracking(self.cu_stream);
        Ok(())
    }

    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g03dab8b2ba76b00718955177a929970c)
    ///
    /// `flags` is passed to [cuGraphInstantiate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1gb53b435e178cccfa37ac87285d2c3fa1)
    pub fn end_capture(
        self: &Arc<Self>,
        flags: sys::CUgraphInstantiate_flags,
    ) -> Result<Option<CudaGraph>, DriverError> {
        self.ctx.bind_to_thread()?;
        let end_res = unsafe { result::stream::end_capture(self.cu_stream) };
        let owned_host_sources = take_captured_host_sources(self.cu_stream);
        let cu_graph = end_res?;
        if cu_graph.is_null() {
            return Ok(None);
        }
        let cu_graph_exec = match unsafe { result::graph::instantiate(cu_graph, flags) } {
            Ok(exec) => exec,
            Err(err) => {
                self.ctx
                    .record_err(unsafe { result::graph::destroy(cu_graph) });
                return Err(err);
            }
        };
        Ok(Some(CudaGraph {
            cu_graph,
            cu_graph_exec,
            stream: self.clone(),
            owned_host_sources,
        }))
    }

    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g37823c49206e3704ae23c7ad78560bca)
    pub fn capture_status(&self) -> Result<sys::CUstreamCaptureStatus, DriverError> {
        self.ctx.bind_to_thread()?;
        unsafe { result::stream::is_capturing(self.cu_stream) }
    }
}

impl CudaGraph {
    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1g6b2dceb3901e71a390d2bd8b0491e471)
    pub fn launch(&self) -> Result<(), DriverError> {
        self.stream.ctx.bind_to_thread()?;
        unsafe { result::graph::launch(self.cu_graph_exec, self.stream.cu_stream) }
    }

    /// Pre-uploads the graph's resources to the device so that the
    /// first [CudaGraph::launch()] does not incur setup overhead.
    ///
    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1gdb81438b083d42a26693f6f2bce150cd)
    pub fn upload(&self) -> Result<(), DriverError> {
        self.stream.ctx.bind_to_thread()?;
        unsafe { result::graph::upload(self.cu_graph_exec, self.stream.cu_stream) }
    }

    /// Returns the number of host-to-device memcpy source buffers owned by this
    /// graph to keep captured host pointers valid across replays.
    pub fn owned_host_memcpy_count(&self) -> usize {
        self.owned_host_sources.len()
    }

    /// Get the underlying [sys::CUgraph].
    ///
    /// # Safety
    /// While this function is marked as safe, actually using the
    /// returned object is unsafe.
    ///
    /// **You must not destroy the graph**, as it is still
    /// owned by the [CudaGraph].
    pub fn cu_graph(&self) -> sys::CUgraph {
        self.cu_graph
    }

    /// Get the underlying [sys::CUgraphExec].
    ///
    /// # Safety
    /// While this function is marked as safe, actually using the
    /// returned object is unsafe.
    ///
    /// **You must not destroy the graph exec**, as it is still
    /// owned by the [CudaGraph].
    pub fn cu_graph_exec(&self) -> sys::CUgraphExec {
        self.cu_graph_exec
    }
}
