//! Resource management for pipelines, models, and images.

use std::ffi::CString;
use std::ptr::NonNull;

use crate::{ObsycError, ObsycResult, common, sys};

/// Resource manager.
///
/// Handles loading and management of:
/// - Image resources
/// - OCR models
/// - Task pipelines
/// - Custom recognizers and actions
use std::sync::Arc;

struct ResourceInner {
    handle: NonNull<sys::ObsycResource>,
    owns_handle: bool,
    custom_actions: std::sync::Mutex<std::collections::HashMap<String, usize>>, // Store pointer address
    custom_recognitions: std::sync::Mutex<std::collections::HashMap<String, usize>>,
    callbacks: std::sync::Mutex<std::collections::HashMap<sys::ObsycSinkId, usize>>,
    event_sinks: std::sync::Mutex<std::collections::HashMap<sys::ObsycSinkId, usize>>,
}

unsafe impl Send for ResourceInner {}
unsafe impl Sync for ResourceInner {}

#[derive(Clone)]
pub struct Resource {
    inner: Arc<ResourceInner>,
}

unsafe impl Send for Resource {}
unsafe impl Sync for Resource {}

impl Resource {
    /// Create a new resource manager.
    pub fn new() -> ObsycResult<Self> {
        let handle = unsafe { sys::ObsycResourceCreate() };
        if let Some(ptr) = NonNull::new(handle) {
            Ok(Self {
                inner: Arc::new(ResourceInner {
                    handle: ptr,
                    owns_handle: true,
                    custom_actions: std::sync::Mutex::new(std::collections::HashMap::new()),
                    custom_recognitions: std::sync::Mutex::new(std::collections::HashMap::new()),
                    callbacks: std::sync::Mutex::new(std::collections::HashMap::new()),
                    event_sinks: std::sync::Mutex::new(std::collections::HashMap::new()),
                }),
            })
        } else {
            Err(ObsycError::NullPointer)
        }
    }

    /// Create a Resource from a raw pointer, taking ownership.
    ///
    /// # Safety
    /// The pointer must be valid and the caller transfers ownership to the Resource.
    /// The Resource will call `ObsycResourceDestroy` when dropped.
    pub unsafe fn from_raw(ptr: *mut sys::ObsycResource) -> ObsycResult<Self> {
        if let Some(handle) = NonNull::new(ptr) {
            Ok(Self {
                inner: Arc::new(ResourceInner {
                    handle,
                    owns_handle: true,
                    custom_actions: std::sync::Mutex::new(std::collections::HashMap::new()),
                    custom_recognitions: std::sync::Mutex::new(std::collections::HashMap::new()),
                    callbacks: std::sync::Mutex::new(std::collections::HashMap::new()),
                    event_sinks: std::sync::Mutex::new(std::collections::HashMap::new()),
                }),
            })
        } else {
            Err(ObsycError::NullPointer)
        }
    }

    /// Load a resource bundle from the specified directory.
    ///
    /// The bundle should contain pipeline definitions, images, and models.
    pub fn post_bundle(&self, path: &str) -> ObsycResult<crate::job::ResJob> {
        let c_path = CString::new(path)?;
        let id = unsafe { sys::ObsycResourcePostBundle(self.inner.handle.as_ptr(), c_path.as_ptr()) };
        Ok(crate::job::Job::for_resource(self, id))
    }

    /// Check if resources have been loaded.
    pub fn loaded(&self) -> bool {
        unsafe { sys::ObsycResourceLoaded(self.inner.handle.as_ptr()) != 0 }
    }

    /// Clear all loaded resources.
    pub fn clear(&self) -> ObsycResult<()> {
        let ret = unsafe { sys::ObsycResourceClear(self.inner.handle.as_ptr()) };
        common::check_bool(ret)
    }

    /// Get the status of a loading operation.
    pub fn status(&self, id: common::ObsycId) -> common::ObsycStatus {
        let status = unsafe { sys::ObsycResourceStatus(self.inner.handle.as_ptr(), id) };
        common::ObsycStatus(status)
    }

    /// Wait for a loading operation to complete.
    pub fn wait(&self, id: common::ObsycId) -> common::ObsycStatus {
        let status = unsafe { sys::ObsycResourceWait(self.inner.handle.as_ptr(), id) };
        common::ObsycStatus(status)
    }

    /// Get the raw resource handle.
    pub fn raw(&self) -> *mut sys::ObsycResource {
        self.inner.handle.as_ptr()
    }

    // === Additional resource loading ===

    /// Load an OCR model from the specified directory.
    pub fn post_ocr_model(&self, path: &str) -> ObsycResult<crate::job::ResJob> {
        let c_path = CString::new(path)?;
        let id =
            unsafe { sys::ObsycResourcePostOcrModel(self.inner.handle.as_ptr(), c_path.as_ptr()) };
        Ok(crate::job::Job::for_resource(self, id))
    }

    /// Load additional pipeline definitions from the specified directory.
    pub fn post_pipeline(&self, path: &str) -> ObsycResult<crate::job::ResJob> {
        let c_path = CString::new(path)?;
        let id =
            unsafe { sys::ObsycResourcePostPipeline(self.inner.handle.as_ptr(), c_path.as_ptr()) };
        Ok(crate::job::Job::for_resource(self, id))
    }

    /// Load image resources from the specified directory.
    pub fn post_image(&self, path: &str) -> ObsycResult<crate::job::ResJob> {
        let c_path = CString::new(path)?;
        let id = unsafe { sys::ObsycResourcePostImage(self.inner.handle.as_ptr(), c_path.as_ptr()) };
        Ok(crate::job::Job::for_resource(self, id))
    }

    // === Pipeline operations ===

    /// Override pipeline parameters with a JSON string.
    pub fn override_pipeline(&self, pipeline_override: &str) -> ObsycResult<()> {
        let c_json = CString::new(pipeline_override)?;
        let ret = unsafe {
            sys::ObsycResourceOverridePipeline(self.inner.handle.as_ptr(), c_json.as_ptr())
        };
        common::check_bool(ret)
    }

    /// Override pipeline with JSON value.
    ///
    /// Convenience method that accepts `serde_json::Value` for pipeline overrides.
    ///
    /// # Example
    /// ```ignore
    /// use serde_json::json;
    /// resource.override_pipeline_json(&json!({
    ///     "MyNode": { "enabled": false }
    /// }))?;
    /// ```
    pub fn override_pipeline_json(&self, pipeline_override: &serde_json::Value) -> ObsycResult<()> {
        self.override_pipeline(&pipeline_override.to_string())
    }

    /// Override the next node list for a specific node.
    ///
    /// # Arguments
    /// * `node_name` - The name of the node to modify
    /// * `next_list` - The new list of next nodes
    pub fn override_next(&self, node_name: &str, next_list: &[&str]) -> ObsycResult<()> {
        let c_name = CString::new(node_name)?;
        let list_buf = crate::buffer::ObsycStringListBuffer::new()?;
        for item in next_list {
            list_buf.append(item)?;
        }
        let ret = unsafe {
            sys::ObsycResourceOverrideNext(
                self.inner.handle.as_ptr(),
                c_name.as_ptr(),
                list_buf.raw(),
            )
        };
        common::check_bool(ret)
    }

    /// Get node data as a JSON string.
    pub fn get_node_data(&self, node_name: &str) -> ObsycResult<Option<String>> {
        let c_name = CString::new(node_name)?;
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe {
            sys::ObsycResourceGetNodeData(self.inner.handle.as_ptr(), c_name.as_ptr(), buffer.raw())
        };
        if ret != 0 {
            Ok(Some(buffer.to_string()))
        } else {
            Ok(None)
        }
    }

    /// Get node data as a deserialized `PipelineData` object.
    pub fn get_node_object(
        &self,
        node_name: &str,
    ) -> ObsycResult<Option<crate::pipeline::PipelineData>> {
        if let Some(json_str) = self.get_node_data(node_name)? {
            let data: crate::pipeline::PipelineData =
                serde_json::from_str(&json_str).map_err(|e| {
                    ObsycError::InvalidConfig(format!("Failed to parse pipeline data: {}", e))
                })?;
            Ok(Some(data))
        } else {
            Ok(None)
        }
    }

    /// Get a list of all node names in the loaded pipelines.
    pub fn node_list(&self) -> ObsycResult<Vec<String>> {
        let buffer = crate::buffer::ObsycStringListBuffer::new()?;
        let ret = unsafe { sys::ObsycResourceGetNodeList(self.inner.handle.as_ptr(), buffer.raw()) };
        if ret != 0 {
            Ok(buffer.to_vec())
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Get a hash of the loaded resources for cache validation.
    pub fn hash(&self) -> ObsycResult<String> {
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe { sys::ObsycResourceGetHash(self.inner.handle.as_ptr(), buffer.raw()) };
        if ret != 0 {
            Ok(buffer.to_string())
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Get valid default parameters for a recognition type as JSON.
    ///
    /// # Arguments
    /// * `reco_type` - The recognition type (e.g. "TemplateMatch", "OCR").
    pub fn get_default_recognition_param(
        &self,
        reco_type: &str,
    ) -> ObsycResult<Option<serde_json::Value>> {
        let c_type = CString::new(reco_type)?;
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe {
            sys::ObsycResourceGetDefaultRecognitionParam(
                self.inner.handle.as_ptr(),
                c_type.as_ptr(),
                buffer.raw(),
            )
        };
        if ret != 0 {
            let json_str = buffer.to_string();
            let val: serde_json::Value = serde_json::from_str(&json_str).map_err(|e| {
                ObsycError::InvalidConfig(format!("Failed to parse default params: {}", e))
            })?;
            Ok(Some(val))
        } else {
            Ok(None)
        }
    }

    /// Get valid default parameters for an action type as JSON.
    ///
    /// # Arguments
    /// * `action_type` - The action type (e.g. "Click", "Swipe").
    pub fn get_default_action_param(
        &self,
        action_type: &str,
    ) -> ObsycResult<Option<serde_json::Value>> {
        let c_type = CString::new(action_type)?;
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe {
            sys::ObsycResourceGetDefaultActionParam(
                self.inner.handle.as_ptr(),
                c_type.as_ptr(),
                buffer.raw(),
            )
        };
        if ret != 0 {
            let json_str = buffer.to_string();
            let val: serde_json::Value = serde_json::from_str(&json_str).map_err(|e| {
                ObsycError::InvalidConfig(format!("Failed to parse default params: {}", e))
            })?;
            Ok(Some(val))
        } else {
            Ok(None)
        }
    }

    // === Inference device ===

    /// Use CPU for inference (default).
    pub fn use_cpu(&self) -> ObsycResult<()> {
        let mut ep: i32 =
            sys::ObsycInferenceExecutionProviderEnum_ObsycInferenceExecutionProvider_CPU as i32;
        let ret1 = unsafe {
            sys::ObsycResourceSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycResOptionEnum_ObsycResOption_InferenceExecutionProvider as i32,
                &mut ep as *mut _ as *mut std::ffi::c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret1)?;

        let mut device: i32 = sys::ObsycInferenceDeviceEnum_ObsycInferenceDevice_CPU as i32;
        let ret2 = unsafe {
            sys::ObsycResourceSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycResOptionEnum_ObsycResOption_InferenceDevice as i32,
                &mut device as *mut _ as *mut std::ffi::c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret2)
    }

    /// Use DirectML for GPU-accelerated inference (Windows only).
    ///
    /// # Arguments
    /// * `device_id` - GPU device index (0 for first GPU)
    pub fn use_directml(&self, device_id: i32) -> ObsycResult<()> {
        let mut ep: i32 =
            sys::ObsycInferenceExecutionProviderEnum_ObsycInferenceExecutionProvider_DirectML as i32;
        let ret1 = unsafe {
            sys::ObsycResourceSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycResOptionEnum_ObsycResOption_InferenceExecutionProvider as i32,
                &mut ep as *mut _ as *mut std::ffi::c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret1)?;

        let mut device = device_id;
        let ret2 = unsafe {
            sys::ObsycResourceSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycResOptionEnum_ObsycResOption_InferenceDevice as i32,
                &mut device as *mut _ as *mut std::ffi::c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret2)
    }

    // === EventSink ===

    /// Register a raw callback to receive events.
    ///
    /// The callback receives event type and details as JSON strings.
    pub fn add_sink<F>(&self, callback: F) -> ObsycResult<sys::ObsycSinkId>
    where
        F: Fn(&str, &str) + Send + Sync + 'static,
    {
        let (cb_fn, cb_arg) = crate::callback::EventCallback::new(callback);
        let sink_id = unsafe { sys::ObsycResourceAddSink(self.inner.handle.as_ptr(), cb_fn, cb_arg) };
        if sink_id != 0 {
            self.inner
                .callbacks
                .lock()
                .unwrap()
                .insert(sink_id, cb_arg as usize);
            Ok(sink_id)
        } else {
            unsafe { crate::callback::EventCallback::drop_callback(cb_arg) };
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Register a strongly-typed event sink.
    ///
    /// This method registers an implementation of the [`EventSink`](crate::event_sink::EventSink) trait
    /// to receive structured notifications from this resource.
    ///
    /// # Arguments
    /// * `sink` - The event sink implementation (must be boxed).
    ///
    /// # Returns
    /// A `ObsycSinkId` which can be used to manually remove the sink later via [`remove_sink`](Self::remove_sink).
    /// The sink will be automatically unregistered and dropped when the `Resource` is dropped.
    pub fn add_event_sink(
        &self,
        sink: Box<dyn crate::event_sink::EventSink>,
    ) -> ObsycResult<sys::ObsycSinkId> {
        let handle_id = self.inner.handle.as_ptr() as crate::common::ObsycId;
        let (cb, arg) = crate::callback::EventCallback::new_sink(handle_id, sink);
        let id = unsafe { sys::ObsycResourceAddSink(self.inner.handle.as_ptr(), cb, arg) };
        if id > 0 {
            self.inner
                .event_sinks
                .lock()
                .unwrap()
                .insert(id, arg as usize);
            Ok(id)
        } else {
            unsafe { crate::callback::EventCallback::drop_sink(arg) };
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Remove a previously registered event sink.
    pub fn remove_sink(&self, sink_id: sys::ObsycSinkId) {
        unsafe { sys::ObsycResourceRemoveSink(self.inner.handle.as_ptr(), sink_id) }
        if let Some(ptr) = self.inner.callbacks.lock().unwrap().remove(&sink_id) {
            unsafe { crate::callback::EventCallback::drop_callback(ptr as *mut std::ffi::c_void) };
        } else if let Some(ptr) = self.inner.event_sinks.lock().unwrap().remove(&sink_id) {
            unsafe { crate::callback::EventCallback::drop_sink(ptr as *mut std::ffi::c_void) };
        }
    }

    /// Remove all registered event sinks.
    pub fn clear_sinks(&self) {
        unsafe { sys::ObsycResourceClearSinks(self.inner.handle.as_ptr()) }
        let mut callbacks = self.inner.callbacks.lock().unwrap();
        for (_, ptr) in callbacks.drain() {
            unsafe { crate::callback::EventCallback::drop_callback(ptr as *mut std::ffi::c_void) };
        }
        let mut event_sinks = self.inner.event_sinks.lock().unwrap();
        for (_, ptr) in event_sinks.drain() {
            unsafe { crate::callback::EventCallback::drop_sink(ptr as *mut std::ffi::c_void) };
        }
    }

    // === Image override ===

    /// Override an image resource at runtime.
    ///
    /// # Arguments
    /// * `image_name` - The name of the image to override
    /// * `image` - The new image buffer to use
    pub fn override_image(
        &self,
        image_name: &str,
        image: &crate::buffer::ObsycImageBuffer,
    ) -> ObsycResult<()> {
        let c_name = CString::new(image_name)?;
        let ret = unsafe {
            sys::ObsycResourceOverrideImage(self.inner.handle.as_ptr(), c_name.as_ptr(), image.raw())
        };
        common::check_bool(ret)
    }

    // === Inference device (extended) ===

    /// Auto-select the best inference execution provider.
    pub fn use_auto_ep(&self) -> ObsycResult<()> {
        let mut ep: i32 =
            sys::ObsycInferenceExecutionProviderEnum_ObsycInferenceExecutionProvider_Auto as i32;
        let ret1 = unsafe {
            sys::ObsycResourceSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycResOptionEnum_ObsycResOption_InferenceExecutionProvider as i32,
                &mut ep as *mut _ as *mut std::ffi::c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret1)?;

        let mut device: i32 = sys::ObsycInferenceDeviceEnum_ObsycInferenceDevice_Auto as i32;
        let ret2 = unsafe {
            sys::ObsycResourceSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycResOptionEnum_ObsycResOption_InferenceDevice as i32,
                &mut device as *mut _ as *mut std::ffi::c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret2)
    }

    /// Use CoreML for inference (macOS only).
    ///
    /// # Arguments
    /// * `coreml_flag` - CoreML configuration flag
    pub fn use_coreml(&self, coreml_flag: i32) -> ObsycResult<()> {
        let mut ep: i32 =
            sys::ObsycInferenceExecutionProviderEnum_ObsycInferenceExecutionProvider_CoreML as i32;
        let ret1 = unsafe {
            sys::ObsycResourceSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycResOptionEnum_ObsycResOption_InferenceExecutionProvider as i32,
                &mut ep as *mut _ as *mut std::ffi::c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret1)?;

        let mut device = coreml_flag;
        let ret2 = unsafe {
            sys::ObsycResourceSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycResOptionEnum_ObsycResOption_InferenceDevice as i32,
                &mut device as *mut _ as *mut std::ffi::c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret2)
    }

    /// Use CUDA for inference (NVIDIA GPU only).
    ///
    /// # Arguments
    /// * `nvidia_gpu_id` - NVIDIA GPU device ID (typically 0 for first GPU)
    pub fn use_cuda(&self, nvidia_gpu_id: i32) -> ObsycResult<()> {
        let mut ep: i32 =
            sys::ObsycInferenceExecutionProviderEnum_ObsycInferenceExecutionProvider_CUDA as i32;
        let ret1 = unsafe {
            sys::ObsycResourceSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycResOptionEnum_ObsycResOption_InferenceExecutionProvider as i32,
                &mut ep as *mut _ as *mut std::ffi::c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret1)?;

        let mut device = nvidia_gpu_id;
        let ret2 = unsafe {
            sys::ObsycResourceSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycResOptionEnum_ObsycResOption_InferenceDevice as i32,
                &mut device as *mut _ as *mut std::ffi::c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret2)
    }

    // === Custom component management ===

    /// Unregister a custom recognition by name.
    pub fn unregister_custom_recognition(&self, name: &str) -> ObsycResult<()> {
        let c_name = CString::new(name)?;
        let ret = unsafe {
            sys::ObsycResourceUnregisterCustomRecognition(self.inner.handle.as_ptr(), c_name.as_ptr())
        };
        if ret != 0 {
            self.inner.custom_recognitions.lock().unwrap().remove(name);
        }
        common::check_bool(ret)
    }

    /// Unregister a custom action by name.
    pub fn unregister_custom_action(&self, name: &str) -> ObsycResult<()> {
        let c_name = CString::new(name)?;
        let ret = unsafe {
            sys::ObsycResourceUnregisterCustomAction(self.inner.handle.as_ptr(), c_name.as_ptr())
        };
        if ret != 0 {
            self.inner.custom_actions.lock().unwrap().remove(name);
        }
        common::check_bool(ret)
    }

    /// Get the list of registered custom recognitions.
    pub fn custom_recognition_list(&self) -> ObsycResult<Vec<String>> {
        let buffer = crate::buffer::ObsycStringListBuffer::new()?;
        let ret = unsafe {
            sys::ObsycResourceGetCustomRecognitionList(self.inner.handle.as_ptr(), buffer.raw())
        };
        if ret != 0 {
            Ok(buffer.to_vec())
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Get the list of registered custom actions.
    pub fn custom_action_list(&self) -> ObsycResult<Vec<String>> {
        let buffer = crate::buffer::ObsycStringListBuffer::new()?;
        let ret = unsafe {
            sys::ObsycResourceGetCustomActionList(self.inner.handle.as_ptr(), buffer.raw())
        };
        if ret != 0 {
            Ok(buffer.to_vec())
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Clear all registered custom recognitions.
    pub fn clear_custom_recognition(&self) -> ObsycResult<()> {
        let ret = unsafe { sys::ObsycResourceClearCustomRecognition(self.inner.handle.as_ptr()) };
        if ret != 0 {
            let mut recos = self.inner.custom_recognitions.lock().unwrap();
            for (_, ptr) in recos.drain() {
                unsafe {
                    let _ = Box::from_raw(ptr as *mut Box<dyn crate::custom::CustomRecognition>);
                }
            }
        }
        common::check_bool(ret)
    }

    /// Clear all registered custom actions.
    pub fn clear_custom_action(&self) -> ObsycResult<()> {
        let ret = unsafe { sys::ObsycResourceClearCustomAction(self.inner.handle.as_ptr()) };
        if ret != 0 {
            let mut actions = self.inner.custom_actions.lock().unwrap();
            for (_, ptr) in actions.drain() {
                unsafe {
                    let _ = Box::from_raw(ptr as *mut Box<dyn crate::custom::CustomAction>);
                }
            }
        }
        common::check_bool(ret)
    }
    pub(crate) fn custom_recognitions(
        &self,
    ) -> &std::sync::Mutex<std::collections::HashMap<String, usize>> {
        &self.inner.custom_recognitions
    }

    pub(crate) fn custom_actions(
        &self,
    ) -> &std::sync::Mutex<std::collections::HashMap<String, usize>> {
        &self.inner.custom_actions
    }
}

impl Drop for ResourceInner {
    fn drop(&mut self) {
        unsafe {
            if self.owns_handle {
                sys::ObsycResourceClearSinks(self.handle.as_ptr());
                {
                    let mut callbacks = self.callbacks.lock().unwrap();
                    for (_, ptr) in callbacks.drain() {
                        let _ = crate::callback::EventCallback::drop_callback(
                            ptr as *mut std::ffi::c_void,
                        );
                    }
                }
                {
                    let mut event_sinks = self.event_sinks.lock().unwrap();
                    for (_, ptr) in event_sinks.drain() {
                        let _ =
                            crate::callback::EventCallback::drop_sink(ptr as *mut std::ffi::c_void);
                    }
                }

                sys::ObsycResourceClearCustomAction(self.handle.as_ptr());
                sys::ObsycResourceClearCustomRecognition(self.handle.as_ptr());

                {
                    let mut actions = self.custom_actions.lock().unwrap();
                    for (_, ptr) in actions.drain() {
                        let _ = Box::from_raw(ptr as *mut Box<dyn crate::custom::CustomAction>);
                    }
                }
                {
                    let mut recos = self.custom_recognitions.lock().unwrap();
                    for (_, ptr) in recos.drain() {
                        let _ =
                            Box::from_raw(ptr as *mut Box<dyn crate::custom::CustomRecognition>);
                    }
                }

                sys::ObsycResourceDestroy(self.handle.as_ptr());
            }
        }
    }
}

/// A borrowed reference to a Resource.
///
/// This is a non-owning view that can be used for read-only operations.
/// It does NOT call destroy when dropped and should only be used while
/// the underlying Resource is still alive.
///
/// Obtained from `Tasker::resource()`.
pub struct ResourceRef<'a> {
    handle: *mut sys::ObsycResource,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> ResourceRef<'a> {
    pub(crate) fn from_ptr(handle: *mut sys::ObsycResource) -> Option<Self> {
        if handle.is_null() {
            None
        } else {
            Some(Self {
                handle,
                _marker: std::marker::PhantomData,
            })
        }
    }

    /// Check if resources have been loaded.
    pub fn loaded(&self) -> bool {
        unsafe { sys::ObsycResourceLoaded(self.handle) != 0 }
    }

    /// Get the status of a loading operation.
    pub fn status(&self, id: common::ObsycId) -> common::ObsycStatus {
        let status = unsafe { sys::ObsycResourceStatus(self.handle, id) };
        common::ObsycStatus(status)
    }

    /// Wait for a loading operation to complete.
    pub fn wait(&self, id: common::ObsycId) -> common::ObsycStatus {
        let status = unsafe { sys::ObsycResourceWait(self.handle, id) };
        common::ObsycStatus(status)
    }

    /// Get resource hash.
    pub fn hash(&self) -> ObsycResult<String> {
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe { sys::ObsycResourceGetHash(self.handle, buffer.raw()) };
        if ret != 0 {
            Ok(buffer.to_string())
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Get valid default parameters for a recognition type as JSON.
    pub fn get_default_recognition_param(
        &self,
        reco_type: &str,
    ) -> ObsycResult<Option<serde_json::Value>> {
        let c_type = std::ffi::CString::new(reco_type)?;
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe {
            sys::ObsycResourceGetDefaultRecognitionParam(self.handle, c_type.as_ptr(), buffer.raw())
        };
        if ret != 0 {
            let json_str = buffer.to_string();
            let val: serde_json::Value = serde_json::from_str(&json_str).map_err(|e| {
                ObsycError::InvalidConfig(format!("Failed to parse default params: {}", e))
            })?;
            Ok(Some(val))
        } else {
            Ok(None)
        }
    }

    /// Get valid default parameters for an action type as JSON.
    pub fn get_default_action_param(
        &self,
        action_type: &str,
    ) -> ObsycResult<Option<serde_json::Value>> {
        let c_type = std::ffi::CString::new(action_type)?;
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe {
            sys::ObsycResourceGetDefaultActionParam(self.handle, c_type.as_ptr(), buffer.raw())
        };
        if ret != 0 {
            let json_str = buffer.to_string();
            let val: serde_json::Value = serde_json::from_str(&json_str).map_err(|e| {
                ObsycError::InvalidConfig(format!("Failed to parse default params: {}", e))
            })?;
            Ok(Some(val))
        } else {
            Ok(None)
        }
    }

    /// Get node list.
    pub fn node_list(&self) -> ObsycResult<Vec<String>> {
        let buffer = crate::buffer::ObsycStringListBuffer::new()?;
        let ret = unsafe { sys::ObsycResourceGetNodeList(self.handle, buffer.raw()) };
        if ret != 0 {
            Ok(buffer.to_vec())
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Get node data as JSON string.
    pub fn get_node_data(&self, node_name: &str) -> ObsycResult<Option<String>> {
        let c_name = std::ffi::CString::new(node_name)?;
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret =
            unsafe { sys::ObsycResourceGetNodeData(self.handle, c_name.as_ptr(), buffer.raw()) };
        if ret != 0 {
            Ok(Some(buffer.to_string()))
        } else {
            Ok(None)
        }
    }

    /// Get the raw handle.
    pub fn raw(&self) -> *mut sys::ObsycResource {
        self.handle
    }
}
