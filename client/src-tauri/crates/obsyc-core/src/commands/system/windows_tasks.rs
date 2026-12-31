use super::*;

struct ComGuard {
    should_uninit: bool,
}

impl ComGuard {
    fn init() -> Result<Self, String> {
        use windows::Win32::Foundation::{RPC_E_CHANGED_MODE, S_FALSE, S_OK};
        use windows::Win32::System::Com::{CoInitializeEx, COINIT_APARTMENTTHREADED};

        // SAFETY: No reserved argument is passed. The guard balances successful initialization on this thread.
        let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        if hr == S_OK || hr == S_FALSE {
            Ok(Self {
                should_uninit: true,
            })
        } else if hr == RPC_E_CHANGED_MODE {
            Ok(Self {
                should_uninit: false,
            })
        } else {
            Err(format!("CoInitializeEx failed: {hr:?}"))
        }
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.should_uninit {
            // SAFETY: This guard owns one successful COM initialization on the current thread.
            unsafe {
                windows::Win32::System::Com::CoUninitialize();
            }
        }
    }
}

struct TaskRootFolder {
    // Field order guarantees `root` is released BEFORE `_com` calls `CoUninitialize`.
    root: windows::Win32::System::TaskScheduler::ITaskFolder,
    _com: ComGuard,
}

fn connect_task_root_folder() -> Result<TaskRootFolder, String> {
    use windows::core::BSTR;
    use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};
    use windows::Win32::System::TaskScheduler::{ITaskService, TaskScheduler};
    use windows::Win32::System::Variant::VARIANT;

    let com = ComGuard::init()?;
    let service: ITaskService =
        // SAFETY: The COM guard is live and the task scheduler implements ITaskService.
        unsafe { CoCreateInstance(&TaskScheduler, None, CLSCTX_INPROC_SERVER) }
            .map_err(|e| format!("CoCreateInstance(TaskScheduler) failed: {e}"))?;
    let empty = VARIANT::default();
    // SAFETY: The service and empty VARIANTs live through the synchronous local connection.
    unsafe { service.Connect(&empty, &empty, &empty, &empty) }
        .map_err(|e| format!("ITaskService::Connect failed: {e}"))?;
    // SAFETY: The connected service and root BSTR are valid for this call.
    let root = unsafe { service.GetFolder(&BSTR::from("\\")) }
        .map_err(|e| format!("ITaskService::GetFolder(\\) failed: {e}"))?;
    Ok(TaskRootFolder { root, _com: com })
}

fn collect_task_exec_paths(
    task: &windows::Win32::System::TaskScheduler::IRegisteredTask,
) -> Vec<String> {
    use windows::core::{Interface, BSTR};
    use windows::Win32::System::TaskScheduler::IExecAction;

    let mut paths = Vec::new();
    // SAFETY: The borrowed task is live in this apartment for the property read.
    let definition_res = unsafe { task.Definition() }.and_then(|def| {
        // SAFETY: The definition stays live in this apartment through the property read.
        unsafe { def.Actions() }
    });
    if let Ok(actions) = definition_res {
        let mut action_count = 0i32;
        // SAFETY: The action collection is live and action_count is writable.
        if unsafe { actions.Count(&mut action_count) }.is_ok() {
            for idx in 1..=action_count {
                // SAFETY: The index is one-based and bounded by the collection count.
                if let Ok(action) = unsafe { actions.get_Item(idx) } {
                    if let Ok(exec) = action.cast::<IExecAction>() {
                        let mut path = BSTR::new();
                        // SAFETY: The queried interface is live and path is an initialized BSTR out parameter.
                        if unsafe { exec.Path(&mut path) }.is_ok() {
                            let s = path.to_string();
                            if !s.trim().is_empty() {
                                paths.push(s);
                            }
                        }
                    }
                }
            }
        }
    }

    if paths.is_empty() {
        // SAFETY: The borrowed task is live in the caller’s COM apartment.
        if let Ok(xml) = unsafe { task.Xml() } {
            paths.extend(extract_xml_commands(&xml.to_string()));
        }
    }
    paths
}

fn enumerate_owned_mxu_tasks(install_dir: &str) -> Result<Vec<String>, String> {
    use windows::Win32::System::TaskScheduler::TASK_ENUM_HIDDEN;
    use windows::Win32::System::Variant::VARIANT;

    let folder = connect_task_root_folder()?;
    let root = &folder.root;
    // SAFETY: The root keeps the COM apartment initialized and the enumeration flag is valid.
    let tasks = unsafe { root.GetTasks(TASK_ENUM_HIDDEN.0) }
        .map_err(|e| format!("ITaskFolder::GetTasks failed: {e}"))?;
    // SAFETY: The returned collection and its apartment remain live.
    let count = unsafe { tasks.Count() }
        .map_err(|e| format!("IRegisteredTaskCollection::Count failed: {e}"))?;

    let mut matched = Vec::new();
    for i in 1..=count {
        // SAFETY: The temporary VARIANT contains a one-based index and lives through the call.
        let Ok(task) = (unsafe { tasks.get_Item(&VARIANT::from(i)) }) else {
            continue;
        };
        // SAFETY: The task and owning apartment remain live through the property read.
        let Ok(name_bstr) = (unsafe { task.Name() }) else {
            continue;
        };
        let name = name_bstr.to_string();
        if !is_mxu_autostart_name(&name) {
            continue;
        }
        let exec_paths = collect_task_exec_paths(&task);
        if exec_paths
            .iter()
            .map(|p| extract_executable_from_command(p))
            .any(|exe| path_belongs_to_install_dir(&exe, install_dir))
        {
            matched.push(name);
        }
    }
    Ok(matched)
}

pub(super) fn delete_owned_mxu_tasks(install_dir: &str) -> Result<usize, String> {
    use windows::core::BSTR;

    let names = enumerate_owned_mxu_tasks(install_dir)?;
    if names.is_empty() {
        return Ok(0);
    }
    let folder = connect_task_root_folder()?;
    let root = &folder.root;
    let mut deleted = 0usize;
    let mut errors = Vec::new();
    for name in names {
        if name.contains(['\\', '/']) || name.contains("..") || name.chars().any(char::is_control) {
            errors.push(format!("{name}: refused unsafe task name"));
            continue;
        }
        // SAFETY: The root is live, the validated name BSTR lives through the call and flags are zero.
        match unsafe { root.DeleteTask(&BSTR::from(name.as_str()), 0) } {
            Ok(()) => deleted += 1,
            Err(err) => errors.push(format!("{name}: {err}")),
        }
    }
    if !errors.is_empty() {
        return Err(errors.join("; "));
    }
    Ok(deleted)
}

fn run_elevated_schtasks_delete(install_dir: &Path) -> Result<i32, String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows::core::{HRESULT, PCWSTR};
    use windows::Win32::Foundation::{
        CloseHandle, ERROR_CANCELLED, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT,
    };
    use windows::Win32::System::Threading::{GetExitCodeProcess, WaitForSingleObject};
    use windows::Win32::UI::Shell::{
        ShellExecuteExW, SEE_MASK_FLAG_NO_UI, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW,
    };
    use windows::Win32::UI::WindowsAndMessaging::SW_HIDE;

    struct HandleGuard(HANDLE);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_invalid() {
                // SAFETY: This guard owns the non-invalid process handle and closes it exactly once.
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    let exe_path = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let params = format!(
        "--delete-schtasks-elevated --install-dir {}",
        quote_windows_arg(&install_dir.to_string_lossy())
    );

    let to_wide = |s: &OsStr| -> Vec<u16> { s.encode_wide().chain(std::iter::once(0)).collect() };
    let verb_w = to_wide(OsStr::new("runas"));
    let file_w = to_wide(exe_path.as_os_str());
    let params_w = to_wide(OsStr::new(&params));

    let mut sei = SHELLEXECUTEINFOW {
        cbSize: std::mem::size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_NOCLOSEPROCESS | SEE_MASK_FLAG_NO_UI,
        lpVerb: PCWSTR(verb_w.as_ptr()),
        lpFile: PCWSTR(file_w.as_ptr()),
        lpParameters: PCWSTR(params_w.as_ptr()),
        nShow: SW_HIDE.0,
        ..Default::default()
    };

    // SAFETY: The sized structure and its NUL-terminated UTF-16 strings live through the call.
    if let Err(err) = unsafe { ShellExecuteExW(&mut sei) } {
        if err.code() == HRESULT::from_win32(ERROR_CANCELLED.0) {
            return Ok(EXIT_ELEVATION_SKIPPED);
        }
        return Err(format!("ShellExecuteExW(runas) failed: {err}"));
    }

    if sei.hProcess.is_invalid() {
        return Err(
            "ShellExecuteExW succeeded without returning a valid process handle".to_string(),
        );
    }
    let handle_guard = HandleGuard(sei.hProcess);

    // 安全软件挂起或子进程卡死时，绝不能让卸载向导永久阻塞。
    const ELEVATED_DELETE_TIMEOUT_MS: u32 = 60_000;
    // SAFETY: The guard retains the process handle throughout the wait.
    let wait_res = unsafe { WaitForSingleObject(handle_guard.0, ELEVATED_DELETE_TIMEOUT_MS) };
    if wait_res == WAIT_TIMEOUT {
        return Err("Elevated scheduled task cleanup timed out after 60s".to_string());
    }
    if wait_res != WAIT_OBJECT_0 {
        return Err(format!(
            "WaitForSingleObject returned unexpected status: {wait_res:?}"
        ));
    }

    let mut child_exit = 0u32;
    // SAFETY: The guard retains the process handle and child_exit is writable.
    unsafe { GetExitCodeProcess(handle_guard.0, &mut child_exit) }
        .map_err(|e| format!("GetExitCodeProcess failed: {e}"))?;

    Ok(child_exit as i32)
}

pub(super) fn cleanup_schtasks_for_uninstall(
    install_dir: &Path,
    no_elevation: bool,
) -> Result<i32, String> {
    let install_dir_str = install_dir.to_string_lossy();
    let matched = enumerate_owned_mxu_tasks(&install_dir_str)?;
    if matched.is_empty() {
        return Ok(EXIT_OK);
    }

    if is_elevated() {
        delete_owned_mxu_tasks(&install_dir_str)?;
        return Ok(EXIT_OK);
    }

    if no_elevation {
        return Ok(EXIT_ELEVATION_SKIPPED);
    }

    run_elevated_schtasks_delete(install_dir)
}

pub(super) fn cleanup_hkcu_run_keys_for_install_dir(install_dir: &str) -> Result<usize, String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows::core::{PCWSTR, PWSTR};
    use windows::Win32::Foundation::{
        ERROR_FILE_NOT_FOUND, ERROR_MORE_DATA, ERROR_NO_MORE_ITEMS, ERROR_SUCCESS,
    };
    use windows::Win32::System::Registry::{
        RegCloseKey, RegDeleteValueW, RegEnumValueW, RegOpenKeyExW, HKEY, HKEY_CURRENT_USER,
        KEY_QUERY_VALUE, KEY_SET_VALUE, REG_EXPAND_SZ, REG_SZ,
    };

    struct RegKeyGuard(HKEY);
    impl Drop for RegKeyGuard {
        fn drop(&mut self) {
            // SAFETY: The guard exclusively owns the opened key and closes it once.
            unsafe {
                let _ = RegCloseKey(self.0);
            }
        }
    }

    let subkey: Vec<u16> = OsStr::new(r"Software\Microsoft\Windows\CurrentVersion\Run")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut hkey = HKEY::default();
    // SAFETY: The subkey string is NUL-terminated and the output key storage is valid.
    let open_err = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(subkey.as_ptr()),
            Some(0),
            KEY_QUERY_VALUE | KEY_SET_VALUE,
            &mut hkey,
        )
    };
    if open_err == ERROR_FILE_NOT_FOUND {
        return Ok(0);
    }
    if open_err != ERROR_SUCCESS {
        return Err(format!("RegOpenKeyExW(Run) failed: {open_err:?}"));
    }
    let key_guard = RegKeyGuard(hkey);

    let mut to_delete: Vec<String> = Vec::new();
    let mut index = 0u32;
    let mut name_buf = vec![0u16; 256];
    let mut data_buf = vec![0u8; 1024];

    loop {
        let mut name_len = name_buf.len() as u32;
        let mut data_len = data_buf.len() as u32;
        let mut value_type = 0u32;

        // SAFETY: The open key is guarded and lengths match the writable buffers in UTF-16 units and bytes.
        let status = unsafe {
            RegEnumValueW(
                key_guard.0,
                index,
                Some(PWSTR(name_buf.as_mut_ptr())),
                &mut name_len,
                None,
                Some(&mut value_type),
                Some(data_buf.as_mut_ptr()),
                Some(&mut data_len),
            )
        };

        if status == ERROR_NO_MORE_ITEMS {
            break;
        }
        if status == ERROR_MORE_DATA {
            let mut grew = false;
            if name_len as usize >= name_buf.len() {
                name_buf.resize(name_len as usize + 64, 0);
                grew = true;
            }
            if data_len as usize > data_buf.len() {
                data_buf.resize(data_len as usize + 256, 0);
                grew = true;
            }
            if !grew {
                name_buf.resize(name_buf.len() * 2, 0);
                data_buf.resize(data_buf.len() * 2, 0);
            }
            continue;
        }
        if status != ERROR_SUCCESS {
            return Err(format!("RegEnumValueW failed at index {index}: {status:?}"));
        }

        index += 1;
        if value_type != REG_SZ.0 && value_type != REG_EXPAND_SZ.0 {
            continue;
        }

        let name = String::from_utf16_lossy(&name_buf[..name_len as usize]);
        if !is_mxu_autostart_name(&name) {
            continue;
        }

        let wide_len = (data_len as usize) / 2;
        let mut wide_data = Vec::with_capacity(wide_len);
        let (chunks, _) = data_buf[..wide_len * 2].as_chunks::<2>();
        for chunk in chunks {
            wide_data.push(u16::from_le_bytes(*chunk));
        }
        while wide_data.last() == Some(&0) {
            wide_data.pop();
        }
        let cmd = String::from_utf16_lossy(&wide_data);
        let exe = extract_executable_from_command(&cmd);
        if path_belongs_to_install_dir(&exe, install_dir) {
            to_delete.push(name);
        }
    }

    let mut deleted = 0usize;
    for name in to_delete {
        let name_w: Vec<u16> = OsStr::new(&name)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: The guarded key is live and name_w contains a NUL-terminated value name.
        let del_status = unsafe { RegDeleteValueW(key_guard.0, PCWSTR(name_w.as_ptr())) };
        if del_status == ERROR_SUCCESS || del_status == ERROR_FILE_NOT_FOUND {
            deleted += 1;
        } else {
            return Err(format!("RegDeleteValueW({name}) failed: {del_status:?}"));
        }
    }
    Ok(deleted)
}

pub(super) fn inspect_schtask_snapshot(
    task_name: &str,
    current_exe: &Path,
    current_dir: &Path,
) -> Option<TaskMigrationSnapshot> {
    use regex::Regex;
    use windows::core::BSTR;

    validate_autostart_task_name(task_name).ok()?;
    let folder = connect_task_root_folder().ok()?;
    // SAFETY: The folder retains its COM guard and the name BSTR lives through the call.
    let task = unsafe { folder.root.GetTask(&BSTR::from(task_name)) }.ok()?;

    // Read native task enabled state via COM instead of matching `<Enabled>` globally in XML
    // (where `<LogonTrigger><Enabled>true</Enabled>` stays true even when the task is disabled).
    // SAFETY: The task interface and its apartment remain live for the property read.
    let enabled = unsafe { task.Enabled() }.ok()?.as_bool();

    // `IRegisteredTask::Xml` returns native UTF-16 `BSTR`, avoiding OEM/GBK codepage loss
    // from `schtasks.exe` stdout on non-ASCII paths.
    // SAFETY: The task and its apartment remain live until the owned XML is copied.
    let xml = unsafe { task.Xml() }.ok()?.to_string();
    let tag_equals = |tag: &str, expected: &str| -> bool {
        let pattern = format!(
            r"(?is)<\s*{}\s*>\s*{}\s*<\s*/\s*{}\s*>",
            regex::escape(tag),
            regex::escape(expected),
            regex::escape(tag)
        );
        Regex::new(&pattern)
            .map(|re| re.is_match(&xml))
            .unwrap_or(false)
    };

    let has_interactive = tag_equals("LogonType", "InteractiveToken");
    let has_delay_30s = tag_equals("Delay", "PT30S");

    let commands = collect_task_exec_paths(&task);
    let current_exe_norm = normalize_windows_path(&current_exe.to_string_lossy());
    let current_dir_str = current_dir.to_string_lossy();

    let mut points_to_current_exe = false;
    let mut points_to_current_dir = false;
    let mut any_existing_target = false;

    for raw_cmd in &commands {
        let exe_str = extract_executable_from_command(raw_cmd);
        let norm_exe = normalize_windows_path(&exe_str);
        if norm_exe == current_exe_norm {
            points_to_current_exe = true;
        }
        if path_belongs_to_install_dir(&exe_str, &current_dir_str) {
            points_to_current_dir = true;
        }
        let cleaned_path = exe_str.trim();
        if !cleaned_path.is_empty() && Path::new(cleaned_path).exists() {
            any_existing_target = true;
        }
    }

    let target_exe_missing_on_disk = !commands.is_empty() && !any_existing_target;

    Some(TaskMigrationSnapshot {
        enabled,
        has_interactive,
        has_delay_30s,
        points_to_current_exe,
        points_to_current_dir,
        target_exe_missing_on_disk,
    })
}
