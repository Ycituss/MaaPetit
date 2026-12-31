//! Asynchronous job management for tracking operation status and results.

use std::ops::Deref;

use crate::{
    ObsycResult,
    common::{ObsycId, ObsycStatus},
    sys,
};

pub type StatusFn<'a> = Box<dyn Fn(ObsycId) -> ObsycStatus + Send + Sync + 'a>;
pub type WaitFn<'a> = Box<dyn Fn(ObsycId) -> ObsycStatus + Send + Sync + 'a>;

/// An asynchronous operation handle.
///
/// Use this to track the status of controller, resource, and tasker operations.
pub struct Job<'a> {
    pub id: ObsycId,
    status_fn: StatusFn<'a>,
    wait_fn: WaitFn<'a>,
}

impl<'a> Job<'a> {
    /// Create a new Job with custom status/wait functions.
    pub fn new(id: ObsycId, status_fn: StatusFn<'a>, wait_fn: WaitFn<'a>) -> Self {
        Self {
            id,
            status_fn,
            wait_fn,
        }
    }

    /// Create a Job for a Tasker operation.
    pub fn for_tasker(tasker: &crate::tasker::Tasker, id: ObsycId) -> Job<'static> {
        let tasker1 = tasker.clone();
        let tasker2 = tasker.clone();
        Job {
            id,
            status_fn: Box::new(move |job_id| {
                ObsycStatus(unsafe { sys::ObsycTaskerStatus(tasker1.raw(), job_id) })
            }),
            wait_fn: Box::new(move |job_id| {
                ObsycStatus(unsafe { sys::ObsycTaskerWait(tasker2.raw(), job_id) })
            }),
        }
    }

    /// Create a Job for a Controller operation.
    pub fn for_controller(controller: &crate::controller::Controller, id: ObsycId) -> Job<'static> {
        let controller1 = controller.clone();
        let controller2 = controller.clone();
        Job {
            id,
            status_fn: Box::new(move |job_id| {
                ObsycStatus(unsafe { sys::ObsycControllerStatus(controller1.raw(), job_id) })
            }),
            wait_fn: Box::new(move |job_id| {
                ObsycStatus(unsafe { sys::ObsycControllerWait(controller2.raw(), job_id) })
            }),
        }
    }

    /// Create a Job for a Resource operation.
    pub fn for_resource(resource: &crate::resource::Resource, id: ObsycId) -> Job<'static> {
        let resource1 = resource.clone();
        let resource2 = resource.clone();
        Job {
            id,
            status_fn: Box::new(move |job_id| {
                ObsycStatus(unsafe { sys::ObsycResourceStatus(resource1.raw(), job_id) })
            }),
            wait_fn: Box::new(move |job_id| {
                ObsycStatus(unsafe { sys::ObsycResourceWait(resource2.raw(), job_id) })
            }),
        }
    }

    /// Block until the operation completes.
    pub fn wait(&self) -> ObsycStatus {
        (self.wait_fn)(self.id)
    }

    /// Get the current status without blocking.
    pub fn status(&self) -> ObsycStatus {
        (self.status_fn)(self.id)
    }

    /// Returns `true` if the operation succeeded.
    pub fn succeeded(&self) -> bool {
        self.status() == ObsycStatus::SUCCEEDED
    }

    /// Returns `true` if the operation failed.
    pub fn failed(&self) -> bool {
        self.status() == ObsycStatus::FAILED
    }

    /// Returns `true` if the operation is running.
    pub fn running(&self) -> bool {
        self.status() == ObsycStatus::RUNNING
    }

    /// Returns `true` if the operation is pending.
    pub fn pending(&self) -> bool {
        self.status() == ObsycStatus::PENDING
    }

    /// Returns `true` if the operation has completed (success or failure).
    pub fn done(&self) -> bool {
        let s = self.status();
        s == ObsycStatus::SUCCEEDED || s == ObsycStatus::FAILED
    }
}

/// An asynchronous operation handle with typed result retrieval.
///
/// Similar to [`Job`] but includes a `get()` method to retrieve the operation result.
pub struct JobWithResult<'a, T> {
    job: Job<'a>,
    get_fn: Box<dyn Fn(ObsycId) -> ObsycResult<Option<T>> + Send + Sync + 'a>,
}

impl<'a, T> Deref for JobWithResult<'a, T> {
    type Target = Job<'a>;

    fn deref(&self) -> &Self::Target {
        &self.job
    }
}

impl<'a, T> JobWithResult<'a, T> {
    /// Create a new JobWithResult with custom status/wait/get functions.
    pub fn new(
        id: ObsycId,
        status_fn: StatusFn<'a>,
        wait_fn: WaitFn<'a>,
        get_fn: impl Fn(ObsycId) -> ObsycResult<Option<T>> + Send + Sync + 'a,
    ) -> Self {
        Self {
            job: Job::new(id, status_fn, wait_fn),
            get_fn: Box::new(get_fn),
        }
    }

    /// Get the operation result.
    ///
    /// # Arguments
    /// * `wait` - If `true`, blocks until the operation completes before getting the result
    pub fn get(&self, wait: bool) -> ObsycResult<Option<T>> {
        if wait {
            self.wait();
        }
        (self.get_fn)(self.job.id)
    }
}

pub type OverridePipelineFn<'a> = Box<dyn Fn(ObsycId, &str) -> ObsycResult<bool> + Send + Sync + 'a>;

/// Task job handle with extended capabilities.
///
/// Inherits from [`JobWithResult`], additionally providing task-specific operations.
pub struct TaskJob<'a, T> {
    job: JobWithResult<'a, T>,
    override_fn: OverridePipelineFn<'a>,
}

impl<'a, T> Deref for TaskJob<'a, T> {
    type Target = JobWithResult<'a, T>;

    fn deref(&self) -> &Self::Target {
        &self.job
    }
}

impl<'a, T> TaskJob<'a, T> {
    /// Create a new TaskJob.
    pub fn new(job: JobWithResult<'a, T>, override_fn: OverridePipelineFn<'a>) -> Self {
        Self { job, override_fn }
    }

    /// Override the pipeline for this task.
    ///
    /// Dynamically modifies the pipeline configuration during task execution.
    ///
    /// # Arguments
    /// * `pipeline_override` - The JSON string for overriding.
    ///
    /// # Returns
    /// * `true` if successful.
    pub fn override_pipeline(&self, pipeline_override: &str) -> ObsycResult<bool> {
        (self.override_fn)(self.job.id, pipeline_override)
    }
}

// === Type Aliases ===

/// Controller operation job.
///
/// Returned by controller methods like `post_click()`, `post_swipe()`.
pub type CtrlJob = Job<'static>;

/// Resource loading job.
///
/// Returned by resource methods like `post_bundle()`.
pub type ResJob = Job<'static>;

/// Task job with result retrieval.
///
/// Returned by `Tasker::post_task()`.
pub type TaskJobWithResult = TaskJob<'static, crate::common::TaskDetail>;

/// Recognition job with result retrieval.
///
/// Returned by `Tasker::post_recognition()`.
pub type RecoJobWithResult = TaskJob<'static, crate::common::RecognitionDetail>;

/// Action job with result retrieval.
///
/// Returned by `Tasker::post_action()`.
pub type ActionJobWithResult = TaskJob<'static, crate::common::ActionDetail>;
