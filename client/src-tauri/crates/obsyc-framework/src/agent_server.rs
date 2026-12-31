//! Agent server for hosting custom components.
//!
//! This module allows hosting custom recognition and action components
//! in a separate process, which can be connected to by AgentClient.

use crate::{ObsycError, ObsycResult, callback, common, sys};
use std::ffi::CString;

/// Static functions for AgentServer management.
///
/// AgentServer hosts custom recognitions and actions that can be
/// accessed remotely by AgentClient instances.
pub struct AgentServer;

impl AgentServer {
    #[inline]
    fn mark_context() {
        crate::mark_agent_server_context();
    }

    /// Register a custom recognition with the AgentServer.
    ///
    /// The recognition will be available to connected AgentClients.
    pub fn register_custom_recognition(
        name: &str,
        reco: Box<dyn crate::custom::CustomRecognition>,
    ) -> ObsycResult<()> {
        Self::mark_context();
        let c_name = CString::new(name)?;
        let reco_ptr = Box::into_raw(Box::new(reco));
        let reco_ptr_void = reco_ptr as *mut std::ffi::c_void;

        unsafe {
            let ret = sys::ObsycAgentServerRegisterCustomRecognition(
                c_name.as_ptr(),
                Some(crate::custom::custom_recognition_trampoline),
                reco_ptr_void,
            );
            if ret == 0 {
                let _ = Box::from_raw(reco_ptr);
                return Err(ObsycError::FrameworkError(0));
            }
        }

        Ok(())
    }

    /// Register a custom action with the AgentServer.
    ///
    /// The action will be available to connected AgentClients.
    pub fn register_custom_action(
        name: &str,
        action: Box<dyn crate::custom::CustomAction>,
    ) -> ObsycResult<()> {
        Self::mark_context();
        let c_name = CString::new(name)?;
        let action_ptr = Box::into_raw(Box::new(action));
        let action_ptr_void = action_ptr as *mut std::ffi::c_void;

        unsafe {
            let ret = sys::ObsycAgentServerRegisterCustomAction(
                c_name.as_ptr(),
                Some(crate::custom::custom_action_trampoline),
                action_ptr_void,
            );
            if ret == 0 {
                let _ = Box::from_raw(action_ptr);
                return Err(ObsycError::FrameworkError(0));
            }
        }
        Ok(())
    }

    /// Add a resource event sink.
    pub fn add_resource_sink<F>(callback: F) -> ObsycResult<sys::ObsycSinkId>
    where
        F: Fn(&str, &str) + Send + Sync + 'static,
    {
        Self::mark_context();
        let (cb, arg) = callback::EventCallback::new(callback);
        let sink_id = unsafe { sys::ObsycAgentServerAddResourceSink(cb, arg) };
        if sink_id != 0 {
            Ok(sink_id)
        } else {
            unsafe { callback::EventCallback::drop_callback(arg) };
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Add a controller event sink.
    pub fn add_controller_sink<F>(callback: F) -> ObsycResult<sys::ObsycSinkId>
    where
        F: Fn(&str, &str) + Send + Sync + 'static,
    {
        Self::mark_context();
        let (cb, arg) = callback::EventCallback::new(callback);
        let sink_id = unsafe { sys::ObsycAgentServerAddControllerSink(cb, arg) };
        if sink_id != 0 {
            Ok(sink_id)
        } else {
            unsafe { callback::EventCallback::drop_callback(arg) };
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Add a tasker event sink.
    pub fn add_tasker_sink<F>(callback: F) -> ObsycResult<sys::ObsycSinkId>
    where
        F: Fn(&str, &str) + Send + Sync + 'static,
    {
        Self::mark_context();
        let (cb, arg) = callback::EventCallback::new(callback);
        let sink_id = unsafe { sys::ObsycAgentServerAddTaskerSink(cb, arg) };
        if sink_id != 0 {
            Ok(sink_id)
        } else {
            unsafe { callback::EventCallback::drop_callback(arg) };
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Add a context event sink.
    pub fn add_context_sink<F>(callback: F) -> ObsycResult<sys::ObsycSinkId>
    where
        F: Fn(&str, &str) + Send + Sync + 'static,
    {
        Self::mark_context();
        let (cb, arg) = callback::EventCallback::new(callback);
        let sink_id = unsafe { sys::ObsycAgentServerAddContextSink(cb, arg) };
        if sink_id != 0 {
            Ok(sink_id)
        } else {
            unsafe { callback::EventCallback::drop_callback(arg) };
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Start the AgentServer.
    ///
    /// # Arguments
    /// * `identifier` - Connection identifier for clients to connect to
    pub fn start_up(identifier: &str) -> ObsycResult<()> {
        Self::mark_context();
        let c_id = CString::new(identifier)?;
        let ret = unsafe { sys::ObsycAgentServerStartUp(c_id.as_ptr()) };
        common::check_bool(ret)
    }

    /// Shut down the AgentServer.
    pub fn shut_down() {
        Self::mark_context();
        unsafe { sys::ObsycAgentServerShutDown() }
    }

    /// Block until the server shuts down.
    pub fn join() {
        Self::mark_context();
        unsafe { sys::ObsycAgentServerJoin() }
    }

    /// Detach the server to run in background.
    pub fn detach() {
        Self::mark_context();
        unsafe { sys::ObsycAgentServerDetach() }
    }
}
