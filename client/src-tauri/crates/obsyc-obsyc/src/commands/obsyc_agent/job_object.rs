use log::warn;
use std::ffi::c_void;
use std::mem::size_of;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::process::Child;
use std::sync::OnceLock;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};

/// 进程级 Job Object 句柄（永不显式关闭，随宿主进程退出由内核自动关闭并终止所有 Agent 子进程）。
struct SendHandle(*mut c_void);
// Win32 Job Object HANDLE 可安全跨线程传给 AssignProcessToJobObject。
// SAFETY: The process-owned job handle has no thread affinity and is never dereferenced.
unsafe impl Send for SendHandle {}
// SAFETY: Concurrent assignments only borrow the kernel handle, which remains open until exit.
unsafe impl Sync for SendHandle {}

static AGENT_JOB: OnceLock<Option<SendHandle>> = OnceLock::new();

pub(super) fn create_kill_on_close_job() -> Result<HANDLE, windows::core::Error> {
    // SAFETY: The handle is freshly created. The information pointer and size match the class and remain valid until return. Failure closes the sole handle.
    unsafe {
        // lpJobAttributes = None 创建不可继承句柄，确保子进程不会继承该 Job 句柄导致引用计数无法归零。
        let job = CreateJobObjectW(None, PCWSTR::null())?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if let Err(err) = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        ) {
            let _ = CloseHandle(job);
            return Err(err);
        }
        Ok(job)
    }
}

/// A per-child job for helpers with a shorter lifetime than the agent host.
/// Dropping the returned handle also stops descendants of a venv launcher.
pub fn child_process_job(child: &Child) -> Result<OwnedHandle, windows::core::Error> {
    let job = create_kill_on_close_job()?;
    // SAFETY: the new, non-inheritable job handle has exactly one owner.
    let owner = unsafe { OwnedHandle::from_raw_handle(job.0) };
    // SAFETY: both handles remain live for the duration of this call.
    unsafe { AssignProcessToJobObject(job, HANDLE(child.as_raw_handle()))? };
    Ok(owner)
}

/// 将 Agent 子进程绑定到 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` Job Object。
/// 即使客户端因托盘退出、重启、崩溃或强制结束而跳过 Rust 析构，操作系统也会自动终止所有 Agent。
pub(super) fn assign_child(child: &Child) {
    let job = AGENT_JOB.get_or_init(|| match create_kill_on_close_job() {
        Ok(handle) => Some(SendHandle(handle.0)),
        Err(err) => {
            warn!("Failed to create agent kill-on-close Job Object: {}", err);
            None
        }
    });
    let Some(job_handle) = job.as_ref() else {
        return;
    };
    let proc_handle = HANDLE(child.as_raw_handle());
    // SAFETY: The global job stays open until exit and child is borrowed through assignment.
    if let Err(err) = unsafe { AssignProcessToJobObject(HANDLE(job_handle.0), proc_handle) } {
        warn!(
            "Failed to assign agent child process (pid={}) to Job Object: {}",
            child.id(),
            err
        );
    }
}

#[cfg(all(test, windows))]
mod agent_job_tests {
    use super::create_kill_on_close_job;
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};
    use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
    use windows::Win32::System::JobObjects::AssignProcessToJobObject;
    use windows::Win32::System::Threading::WaitForSingleObject;

    #[test]
    fn closing_kill_on_close_job_terminates_assigned_child() {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let job = create_kill_on_close_job().expect("create kill-on-close job");
        let mut child = Command::new("cmd.exe")
            .args(["/d", "/c", "set /p line="])
            .stdin(Stdio::piped())
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn child");

        // SAFETY: The child and new job are live during assignment. The sole job handle is closed once.
        unsafe {
            AssignProcessToJobObject(job, HANDLE(child.as_raw_handle()))
                .expect("assign child to job");
            CloseHandle(job).expect("close job handle");
        }

        // The process handle is valid while child is owned here.
        // SAFETY: The owned child keeps its process handle live for the entire wait.
        let exited =
            unsafe { WaitForSingleObject(HANDLE(child.as_raw_handle()), 3000) } == WAIT_OBJECT_0;
        if !exited {
            let _ = child.kill();
        }
        child.wait().unwrap();
        assert!(exited, "child process should be terminated when job closes");
    }
}
