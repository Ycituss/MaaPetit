use super::*;

#[test]
fn cancelled_probe_never_spawns_python() {
    let stop = crate::StopSignal::default();
    stop.set(crate::StopReason::User);
    assert_eq!(
        probe_agent_runtime(Path::new("missing-python"), ".", &stop),
        Err("MXU_PRE_ACTION_CANCELLED".into())
    );
}

#[test]
fn cold_start_can_stop_without_a_socket_peer() {
    let (_tx, rx) = std::sync::mpsc::channel();
    let stop = crate::StopSignal::default();
    let trigger = stop.clone();
    let worker = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        trigger.set(crate::StopReason::User);
    });
    let start = Instant::now();
    let result = wait_for_agent_ready(&rx, &stop, Duration::from_secs(3));
    worker.join().unwrap();
    assert_eq!(result, Err("MXU_PRE_ACTION_CANCELLED"));
    assert!(start.elapsed() < Duration::from_secs(1));
}

#[test]
fn ready_handshake_respects_budget_and_prior_stop() {
    let (tx, rx) = std::sync::mpsc::channel();
    let stop = crate::StopSignal::default();
    let budget = Duration::from_secs(60);
    tx.send(()).unwrap();
    assert_eq!(wait_for_agent_ready(&rx, &stop, budget), Ok(2_000));
    tx.send(()).unwrap();
    assert!(matches!(
        wait_for_agent_ready(&rx, &stop, Duration::from_millis(500)),
        Ok(1..=500)
    ));
    tx.send(()).unwrap();
    stop.set(crate::StopReason::User);
    assert_eq!(
        wait_for_agent_ready(&rx, &stop, budget),
        Err("MXU_PRE_ACTION_CANCELLED")
    );
}

#[test]
fn missing_ready_signal_fails_on_timeout_or_eof() {
    let (tx, rx) = std::sync::mpsc::channel();
    let stop = crate::StopSignal::default();
    assert_eq!(
        wait_for_agent_ready(&rx, &stop, Duration::ZERO),
        Err("等待 Agent 服务就绪超时")
    );
    drop(tx);
    assert_eq!(
        wait_for_agent_ready(&rx, &stop, Duration::from_secs(60)),
        Err("Agent 在服务就绪前已关闭输出")
    );
}

#[test]
fn cancellation_reaches_the_child_during_native_connect() {
    #[cfg(windows)]
    let mut command = {
        use std::os::windows::process::CommandExt;
        let mut cmd = Command::new("cmd.exe");
        cmd.args(["/d", "/c", "set /p line="])
            .creation_flags(0x0800_0000);
        cmd
    };
    #[cfg(not(windows))]
    let mut command = Command::new("cat");
    let child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let (mut process, stdout, _) = Process::attach(child);
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let eof = std::io::copy(&mut stdout.unwrap(), &mut std::io::sink());
        let _ = tx.send(eof);
    });
    let stop = crate::StopSignal::default();
    process.handshake(&stop, || {
        stop.set(crate::StopReason::User);
        rx.recv_timeout(Duration::from_secs(3))
            .expect("child did not close stdout")
            .unwrap();
    });
}

#[test]
fn closing_the_output_queue_drains_both_streams_in_order() {
    let (tx, rx) = std::sync::mpsc::sync_channel(4);
    tx.send(("stdout", "first".into())).unwrap();
    tx.send(("stderr", "last".into())).unwrap();
    drop(tx);
    assert_eq!(
        batch(&rx, Duration::from_secs(1)),
        Some(("mixed", "first\nlast".into()))
    );
    assert!(batch(&rx, Duration::ZERO).is_none());
}

#[test]
fn parses_structured_radiant_catch_event() {
    let line = concat!(
        "__OBSYC_EVENT_V1__",
        r#"{"v":1,"event_id":"1d8ee7b79ce34f92bbf2281c64ec93ab","kind":"fishing.radiant_catch","occurred_at":"2026-12-12T16:08:01.284+08:00","data":{"mode":"coastal","fish_name":"青鱼","cast_index":12}}"#
    );
    let event = parse_agent_event_line(line)
        .expect("parse client event")
        .expect("recognized client event");
    assert_eq!(event.v, 1);
    assert_eq!(event.kind, "fishing.radiant_catch");
    assert_eq!(event.instance_id, "");
    assert_eq!(event.data.mode, "coastal");
    assert_eq!(event.data.fish_name.as_deref(), Some("青鱼"));
    assert_eq!(event.data.cast_index, Some(12));
}

#[test]
fn parses_inland_lake_radiant_catch_event() {
    let line = concat!(
        "__OBSYC_EVENT_V1__",
        r#"{"v":1,"event_id":"1d8ee7b79ce34f92bbf2281c64ec93ab","kind":"fishing.radiant_catch","occurred_at":"2026-12-12T16:08:01.284+08:00","data":{"mode":"inland_lake","fish_name":"鲤鱼","cast_index":4}}"#
    );
    let event = parse_agent_event_line(line)
        .expect("parse client event")
        .expect("recognized client event");
    assert_eq!(event.data.mode, "inland_lake");
    assert_eq!(event.data.fish_name.as_deref(), Some("鲤鱼"));
    assert_eq!(event.data.cast_index, Some(4));
    assert!(event.data.route.is_none());
    assert!(serde_json::to_value(&event.data)
        .unwrap()
        .get("route")
        .is_none());

    let six = line.replace(r#""inland_lake""#, r#""inland_lake","route":"six_ponds""#);
    let data = parse_agent_event_line(&six).unwrap().unwrap().data;
    assert_eq!(data.route.as_deref(), Some("six_ponds"));
    assert_eq!(serde_json::to_value(&data).unwrap()["route"], "six_ponds");
}

#[test]
fn ignores_plain_output_and_rejects_malformed_client_events() {
    assert!(parse_agent_event_line("normal agent output")
        .expect("plain output")
        .is_none());
    assert!(parse_agent_event_line("__OBSYC_EVENT_V1__not-json").is_err());
    assert!(parse_agent_event_line(concat!(
        "__OBSYC_EVENT_V1__",
        r#"{"v":2,"event_id":"1d8ee7b79ce34f92bbf2281c64ec93ab","kind":"fishing.radiant_catch","occurred_at":"now","data":{"mode":"coastal","fish_name":null,"cast_index":null}}"#
    ))
    .is_err());
    assert!(parse_agent_event_line(concat!(
        "__OBSYC_EVENT_V1__",
        r#"{"v":1,"event_id":"bad id","kind":"fishing.radiant_catch","occurred_at":"now","data":{"mode":"coastal","fish_name":null,"cast_index":null}}"#
    ))
    .is_err());
    assert!(parse_agent_event_line(concat!(
        "__OBSYC_EVENT_V1__",
        r#"{"v":1,"event_id":"1d8ee7b79ce34f92bbf2281c64ec93ab","kind":"fishing.radiant_catch","occurred_at":"now","data":{"mode":"spot","fish_name":null,"cast_index":null}}"#
    ))
    .is_err());
}

#[test]
fn connect_timeout_defaults_to_bounded_value() {
    assert_eq!(
        effective_connect_timeout(None),
        DEFAULT_AGENT_CONNECT_TIMEOUT_MS
    );
    // 显式 `-1`（ObsycFramework 的无限等待）也必须被收敛。
    assert_eq!(
        effective_connect_timeout(Some(-1)),
        DEFAULT_AGENT_CONNECT_TIMEOUT_MS
    );
    // 误配的 `0` / 其他非正值同样不能透传给底层。
    assert_eq!(
        effective_connect_timeout(Some(0)),
        DEFAULT_AGENT_CONNECT_TIMEOUT_MS
    );
    assert_eq!(
        effective_connect_timeout(Some(-5)),
        DEFAULT_AGENT_CONNECT_TIMEOUT_MS
    );
    assert_eq!(effective_connect_timeout(Some(5_000)), 5_000);
}

#[cfg(windows)]
#[test]
fn probes_only_python_executables() {
    assert!(is_python_executable(Path::new(r"C:\app\python\python.exe")));
    assert!(is_python_executable(Path::new("./python/PYTHON.EXE")));
    assert!(!is_python_executable(Path::new("./python/python3.dll")));
    assert!(!is_python_executable(Path::new("./node/node.exe")));
}

#[cfg(unix)]
#[test]
fn resolves_bundled_windows_python_to_unix_interpreter() {
    use std::fs;

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let unique = format!(
        "obsyc-agent-exec-{}-{}",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    );
    let guard = TempDirGuard(std::env::temp_dir().join(unique));
    let cwd = &guard.0;
    fs::create_dir_all(cwd.join(".venv/bin")).unwrap();
    let venv_python = cwd.join(".venv/bin/python3");
    fs::write(&venv_python, b"").unwrap();
    let cwd_str = cwd.to_str().unwrap();

    let venv = resolve_agent_exec_path_with_env("./python/python.exe", cwd_str, None);
    assert_eq!(venv, venv_python);
    assert_eq!(
        resolve_agent_exec_path_with_env("./python/python.exe", cwd_str, Some("   \t ")),
        venv_python
    );
    assert_eq!(
        resolve_agent_exec_path_with_env("python3.12", cwd_str, None),
        PathBuf::from("python3.12")
    );
    assert_eq!(
        resolve_agent_exec_path_with_env("/opt/python/bin/python3", cwd_str, None),
        PathBuf::from("/opt/python/bin/python3")
    );
    assert_eq!(
        resolve_agent_exec_path_with_env(
            "./python/python.exe",
            cwd.join("missing").to_str().unwrap(),
            None
        ),
        PathBuf::from("python3")
    );
    assert_eq!(
        resolve_agent_exec_path_with_env(
            "./python/python.exe",
            cwd_str,
            Some(" /custom/venv/bin/python ")
        ),
        PathBuf::from("/custom/venv/bin/python")
    );
    assert_eq!(
        resolve_agent_exec_path_with_env(
            "./python/python.exe",
            cwd_str,
            Some("./.venv/bin/python3")
        ),
        venv_python
    );
}

#[cfg(unix)]
#[test]
fn probes_only_python_executables_on_unix() {
    assert!(is_python_executable(Path::new("python")));
    assert!(is_python_executable(Path::new("python3")));
    assert!(is_python_executable(Path::new("/usr/bin/python3.12")));
    assert!(!is_python_executable(Path::new("python.")));
    assert!(!is_python_executable(Path::new("python3.")));
    assert!(!is_python_executable(Path::new("python.3")));
    assert!(!is_python_executable(Path::new("python3.so")));
    assert!(!is_python_executable(Path::new("python3.12-config")));
    assert!(!is_python_executable(Path::new("./node")));
}

#[cfg(all(windows, debug_assertions))]
#[test]
fn bundled_python_takes_precedence_over_the_dev_venv() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let resolve = || resolve_agent_exec_path("./python/python.exe", root.to_str().unwrap());
    let venv = root.join(".venv/Scripts/python.exe");
    std::fs::create_dir_all(venv.parent().unwrap()).unwrap();
    std::fs::write(&venv, []).unwrap();
    assert_eq!(resolve(), venv);

    let bundled = root.join("python/python.exe");
    std::fs::create_dir_all(bundled.parent().unwrap()).unwrap();
    std::fs::write(&bundled, []).unwrap();
    assert_eq!(resolve(), bundled);
}

#[cfg(windows)]
#[test]
fn missing_dll_exit_code_becomes_readable_error() {
    let error = classify_runtime_probe(Some(-1073741515), false, "", "").unwrap_err();
    assert!(error.contains("0xC0000135"), "unexpected: {error}");
    assert!(error.contains("解压不完整"));
}

#[test]
fn zero_output_with_exit_code_names_the_exit_code() {
    let error = classify_runtime_probe(Some(7), false, "", "").unwrap_err();
    assert!(error.contains("退出码 7"));
    assert!(error.contains("0x00000007"));
    assert!(error.contains("无法启动"));
}

#[test]
fn zero_output_without_exit_code_is_reported() {
    let error = classify_runtime_probe(None, false, "", "").unwrap_err();
    assert!(error.contains("没有任何输出"));
}

#[test]
fn python_traceback_is_kept_for_humans() {
    let stderr = "Traceback (most recent call last):\n  File \"main.py\", line 3, in <module>\nImportError: no obsyc\n";
    let error = classify_runtime_probe(Some(1), false, "", stderr).unwrap_err();
    // 面向用户的是最后一行的真实原因，而不是 `Traceback (most recent call last):`。
    assert!(error.contains("ImportError: no obsyc"), "unexpected: {error}");
    assert!(!error.contains("Traceback (most recent call last):"));
    assert!(error.contains("退出码 1"));
    assert!(!error.contains("Some("), "unexpected: {error}");
}

#[test]
fn exception_line_wins_over_trailing_warning() {
    let stderr = "Traceback (most recent call last):\n  File \"x.py\", line 1, in <module>\nModuleNotFoundError: No module named 'obsyc'\n  warnings.warn(\"deprecated\")\n";
    let error = classify_runtime_probe(Some(1), false, "", stderr).unwrap_err();
    assert!(
        error.contains("ModuleNotFoundError: No module named 'obsyc'"),
        "unexpected: {error}"
    );
}

#[test]
fn probe_stderr_without_traceback_falls_back_to_last_line() {
    let error = classify_runtime_probe(Some(2), false, "", "fatal: cannot init\n").unwrap_err();
    assert!(error.contains("fatal: cannot init"), "unexpected: {error}");
    assert!(error.contains("退出码 2"));
}

#[test]
fn missing_exit_code_is_reported_as_unknown() {
    let error = classify_runtime_probe(None, false, "", "boom\n").unwrap_err();
    assert!(error.contains("退出码 未知"), "unexpected: {error}");
}

#[test]
fn healthy_version_output_passes() {
    assert!(classify_runtime_probe(Some(0), true, "3.12.10 (main)", "").is_ok());
}

#[test]
fn recent_output_keeps_only_the_tail() {
    let recent = recent_output_new();
    for index in 0..(RECENT_OUTPUT_LINES + 3) {
        push_recent_output(&recent, "stdout", &format!("line-{index}"));
    }
    let tail = recent_output_tail(&recent);
    assert!(!tail.contains("line-0"));
    assert!(tail.contains(&format!("line-{}", RECENT_OUTPUT_LINES + 2)));
    assert_eq!(tail.matches('|').count(), RECENT_OUTPUT_LINES - 1);
}

#[test]
fn probe_output_is_truncated_for_display() {
    let long = "x".repeat(1000);
    let truncated = truncate_for_log(&long, 10);
    assert_eq!(truncated.chars().count(), 11);
    assert!(truncated.ends_with('…'));
    assert_eq!(truncate_for_log("short", 10), "short");
}
