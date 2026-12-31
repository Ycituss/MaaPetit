use super::*;

fn os_args(items: &[&str]) -> Vec<OsString> {
    items.iter().map(OsString::from).collect()
}

fn make_unique_temp_dir(label: &str) -> PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};
    let dir = std::env::temp_dir().join(format!(
        "obsyc-{label}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn refuses_unsafe_roots_and_relative_paths_but_accepts_real_install_dirs() {
    assert!(is_unsafe_install_dir(Path::new("")));
    assert!(is_unsafe_install_dir(Path::new("relative/dir")));
    assert!(is_unsafe_install_dir(Path::new("relative\\dir")));

    #[cfg(windows)]
    {
        assert!(is_unsafe_install_dir(Path::new("C:\\")));
        assert!(is_unsafe_install_dir(Path::new("C:")));
        assert!(is_unsafe_install_dir(Path::new("C:Obsyc")));
        assert!(is_unsafe_install_dir(Path::new("\\Obsyc")));
        assert!(is_unsafe_install_dir(Path::new("\\\\server\\share")));
        assert!(is_unsafe_install_dir(Path::new("C:\\Users\\..\\Obsyc")));
        assert!(!is_unsafe_install_dir(Path::new(
            "C:\\Users\\me\\Programs\\Obsyc"
        )));
        assert!(!is_unsafe_install_dir(Path::new(
            "\\\\server\\share\\Obsyc"
        )));
    }

    #[cfg(not(windows))]
    {
        assert!(is_unsafe_install_dir(Path::new("/")));
        assert!(is_unsafe_install_dir(Path::new("/home/../Obsyc")));
        assert!(!is_unsafe_install_dir(Path::new("/home/me/Obsyc")));
    }
}

#[test]
fn maintenance_cli_ignores_normal_gui_flags() {
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&["Obsyc"])),
        None
    );
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&[
            "Obsyc",
            "--autostart",
            "-i",
            "foo",
            "-q"
        ])),
        None
    );
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&["Obsyc", "-h"])),
        None
    );
}

#[test]
fn maintenance_cli_help_returns_zero() {
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&[
            "Obsyc",
            "--uninstall-cleanup",
            "--help"
        ])),
        Some(EXIT_OK)
    );
}

#[test]
fn maintenance_cli_invalid_usage_returns_64() {
    // Missing --install-dir
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&["Obsyc", "--uninstall-cleanup"])),
        Some(EXIT_CLI_USAGE)
    );
    // Unknown flag must not fall through to GUI
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&[
            "Obsyc",
            "--uninstall-cleanup",
            "--bogus-flag"
        ])),
        Some(EXIT_CLI_USAGE)
    );
    // Conflicting modes
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&[
            "Obsyc",
            "--uninstall-cleanup",
            "--delete-schtasks-elevated",
            "--install-dir",
            "/tmp/x"
        ])),
        Some(EXIT_CLI_USAGE)
    );
    // --delete-schtasks-elevated without --install-dir or combined with --clear-credentials
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&["Obsyc", "--delete-schtasks-elevated"])),
        Some(EXIT_CLI_USAGE)
    );
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&[
            "Obsyc",
            "--delete-schtasks-elevated",
            "--clear-credentials",
            "--install-dir",
            "/tmp/x"
        ])),
        Some(EXIT_CLI_USAGE)
    );
    // Empty --project or empty/unsafe --install-dir must not fall back to clearing every project
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&[
            "Obsyc",
            "--clear-credentials",
            "--project",
            "   "
        ])),
        Some(EXIT_CLI_USAGE)
    );
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&[
            "Obsyc",
            "--clear-credentials",
            "--install-dir",
            ""
        ])),
        Some(EXIT_CLI_USAGE)
    );
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&[
            "Obsyc",
            "--clear-credentials",
            "--install-dir",
            "   "
        ])),
        Some(EXIT_CLI_USAGE)
    );
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&[
            "Obsyc",
            "--uninstall-cleanup",
            "--install-dir",
            "C:\\"
        ])),
        Some(EXIT_CLI_USAGE)
    );
    // --clear-credentials --install-dir without interface.json must refuse instead of clearing all
    let empty_dir = make_unique_temp_dir("clear-creds-no-iface");
    let empty_dir_str = empty_dir.to_string_lossy().into_owned();
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&os_args(&[
            "Obsyc",
            "--clear-credentials",
            "--install-dir",
            &empty_dir_str
        ])),
        Some(EXIT_CLI_USAGE)
    );
    let _ = std::fs::remove_dir_all(&empty_dir);
}

#[test]
fn path_normalization_and_directory_boundary_matching() {
    assert!(path_belongs_to_install_dir(
        r#""C:\Obsyc\Obsyc.exe""#,
        r"C:\Obsyc"
    ));
    assert!(path_belongs_to_install_dir(
        r"\\?\C:\Obsyc\Obsyc.exe",
        r"c:\obsyc\"
    ));
    assert!(path_belongs_to_install_dir(
        r"C:/Program Files/Obsyc/Obsyc.exe",
        r"C:\Program Files\Obsyc"
    ));
    // Prefix collision guard: C:\Obsyc must NOT match C:\Obsyc2
    assert!(!path_belongs_to_install_dir(
        r"C:\Obsyc2\Obsyc.exe",
        r"C:\Obsyc"
    ));
    assert!(!path_belongs_to_install_dir("", r"C:\Obsyc"));
    assert!(!path_belongs_to_install_dir(
        r"C:\Obsyc\Obsyc.exe",
        ""
    ));
}

#[test]
fn xml_command_extraction_and_entity_decoding() {
    let xml = r#"
        <Task>
          <Actions>
            <Exec>
              <Command>&quot;C:\Apps\R&amp;D\Obsyc.exe&quot;</Command>
              <Arguments>--autostart</Arguments>
            </Exec>
          </Actions>
        </Task>
    "#;
    let cmds = extract_xml_commands(xml);
    assert_eq!(cmds, vec![r#""C:\Apps\R&D\Obsyc.exe""#]);
    assert!(path_belongs_to_install_dir(&cmds[0], r"C:\Apps\R&D"));
    assert_eq!(decode_xml_entities("A&amp;B&apos;C&#39;&#x26;"), "A&B'C'&");
}

#[test]
fn extract_executable_from_quoted_and_unquoted_commands() {
    assert_eq!(
        extract_executable_from_command(r#""C:\Program Files\Obsyc\Obsyc.exe" --autostart"#),
        r"C:\Program Files\Obsyc\Obsyc.exe"
    );
    assert_eq!(
        extract_executable_from_command(r"C:\Program Files\Obsyc\Obsyc.exe --autostart"),
        r"C:\Program Files\Obsyc\Obsyc.exe"
    );
    assert_eq!(
        extract_executable_from_command(r"C:\Obsyc\Obsyc.exe"),
        r"C:\Obsyc\Obsyc.exe"
    );
}

#[test]
fn quote_windows_arg_handles_trailing_backslash_and_quotes() {
    assert_eq!(quote_windows_arg(r"C:\Obsyc\"), r#""C:\Obsyc\\""#);
    assert_eq!(quote_windows_arg(r#"C:\a\"b"#), r#""C:\a\\\"b""#);
    assert_eq!(
        quote_windows_arg(r"C:\Program Files\Obsyc"),
        r#""C:\Program Files\Obsyc""#
    );
}

#[test]
fn autostart_task_name_formatting_and_validation() {
    assert_eq!(autostart_task_name(None).as_deref(), Ok("MXU"));
    assert_eq!(autostart_task_name(Some("")).as_deref(), Ok("MXU"));
    assert_eq!(autostart_task_name(Some("   ")).as_deref(), Ok("MXU"));
    assert_eq!(
        autostart_task_name(Some("Obsyc")).as_deref(),
        Ok("MXU-Obsyc")
    );
    assert_eq!(
        autostart_task_name(Some(" Obsyc ")).as_deref(),
        Ok("MXU-Obsyc")
    );
    // 合法的带空格、连字符、下划线、版本号点号与中文项目名均应放行
    assert_eq!(
        autostart_task_name(Some("Obsyc Beta-1.0_rc1")).as_deref(),
        Ok("MXU-Obsyc Beta-1.0_rc1")
    );
    assert_eq!(
        autostart_task_name(Some("星布谷地 助手")).as_deref(),
        Ok("MXU-星布谷地 助手")
    );

    let exact_max_suffix = "a".repeat(MAX_AUTOSTART_TASK_NAME_CHARS - "MXU-".len());
    assert!(autostart_task_name(Some(&exact_max_suffix)).is_ok());

    // 拒绝路径分隔符、目录穿越、空字节、控制字符、非法字符与超长后缀
    let invalid_suffixes = [
        r"\Windows\SystemTask",
        r"..\Microsoft\Windows\Defrag",
        r"sub\task",
        "sub/task",
        "..",
        "foo..bar",
        ".",
        "foo.",
        "foo\0bar",
        "\0",
        "\n",
        "\r\n",
        "\t",
        "foo\nbar",
        "foo\x1bbar",
        "foo*bar",
        "foo?bar",
        "foo:bar",
        "foo\"bar",
        "foo<bar",
        "foo>bar",
        "foo|bar",
    ];
    for bad in invalid_suffixes {
        assert!(
            autostart_task_name(Some(bad)).is_err(),
            "suffix {bad:?} must be rejected"
        );
    }

    let overlong_suffix = "a".repeat(MAX_AUTOSTART_TASK_NAME_CHARS - "MXU-".len() + 1);
    assert!(autostart_task_name(Some(&overlong_suffix)).is_err());

    let overlong_spaces = " ".repeat(MAX_AUTOSTART_TASK_NAME_CHARS + 1);
    assert!(autostart_task_name(Some(&overlong_spaces)).is_err());

    // 直接校验完整任务名：拒绝空串、纯空白、首尾空白与前导 '-'
    assert!(validate_autostart_task_name("MXU").is_ok());
    assert!(validate_autostart_task_name("Obsyc").is_ok());
    assert!(validate_autostart_task_name("MXU-Obsyc Beta").is_ok());
    for bad_name in [
        "", "   ", " MXU", "MXU ", "-flag", r"MXU\sub", "MXU/sub", "MXU..bad", "MXU.", "MXU\0",
        "MXU\n",
    ] {
        assert!(
            validate_autostart_task_name(bad_name).is_err(),
            "task name {bad_name:?} must be rejected"
        );
    }
}

#[test]
fn build_schtask_tr_command_quotes_valid_paths_and_rejects_control_or_quote_chars() {
    assert_eq!(
        build_schtask_tr_command(Path::new(r"C:\Program Files\Obsyc\Obsyc.exe")).as_deref(),
        Ok(r#""C:\Program Files\Obsyc\Obsyc.exe" --autostart"#)
    );
    assert!(build_schtask_tr_command(Path::new("")).is_err());
    assert!(build_schtask_tr_command(Path::new("   ")).is_err());
    assert!(build_schtask_tr_command(Path::new("C:\\Obsyc\"evil.exe")).is_err());
    assert!(build_schtask_tr_command(Path::new("C:\\Obsyc\0.exe")).is_err());
    assert!(build_schtask_tr_command(Path::new("C:\\Obsyc\n.exe")).is_err());
}

#[test]
fn migrate_legacy_autostart_anti_hijack_rules() {
    let healthy_other = TaskMigrationSnapshot {
        enabled: true,
        has_interactive: true,
        has_delay_30s: true,
        points_to_current_exe: false,
        points_to_current_dir: false,
        target_exe_missing_on_disk: false,
    };
    let legacy_ours = TaskMigrationSnapshot {
        enabled: true,
        has_interactive: false,
        has_delay_30s: false,
        points_to_current_exe: true,
        points_to_current_dir: true,
        target_exe_missing_on_disk: false,
    };
    let disabled_ours = TaskMigrationSnapshot {
        enabled: false,
        ..legacy_ours.clone()
    };
    let stale_missing = TaskMigrationSnapshot {
        enabled: true,
        has_interactive: true,
        has_delay_30s: true,
        points_to_current_exe: false,
        points_to_current_dir: false,
        target_exe_missing_on_disk: true,
    };

    // Portable instance must NOT migrate if legacy points to healthy other install
    assert!(!should_migrate_legacy_mxu_task(
        "MXU-Obsyc",
        Some(&healthy_other),
        None
    ));
    // Must NOT overwrite healthy target belonging to another install
    assert!(!should_migrate_legacy_mxu_task(
        "MXU-Obsyc",
        Some(&legacy_ours),
        Some(&healthy_other)
    ));
    // Must NOT migrate disabled legacy task
    assert!(!should_migrate_legacy_mxu_task(
        "MXU-Obsyc",
        Some(&disabled_ours),
        None
    ));
    // Should migrate enabled legacy task belonging to current dir when target absent
    assert!(should_migrate_legacy_mxu_task(
        "MXU-Obsyc",
        Some(&legacy_ours),
        None
    ));
    // Should migrate if target is stale/missing on disk
    assert!(should_migrate_legacy_mxu_task(
        "MXU-Obsyc",
        Some(&legacy_ours),
        Some(&stale_missing)
    ));

    // Refresh rules: never hijack healthy other install
    assert!(!should_refresh_target_task(Some(&healthy_other)));
    assert!(!should_refresh_target_task(Some(&disabled_ours)));
    // Refresh our own task missing InteractiveToken/PT30S
    assert!(should_refresh_target_task(Some(&legacy_ours)));
    // Refresh stale missing-on-disk task
    assert!(should_refresh_target_task(Some(&stale_missing)));
}

#[test]
fn resolve_uninstall_project_name_prefers_interface_json_and_never_falls_back_to_all() {
    let dir = make_unique_temp_dir("uninstall-proj");

    // Both missing -> None (must not clear all)
    assert_eq!(resolve_uninstall_project_name(&dir, None), None);
    assert_eq!(resolve_uninstall_project_name(&dir, Some("   ")), None);

    // Fallback to --project when interface.json absent
    assert_eq!(
        resolve_uninstall_project_name(&dir, Some("FallbackProj")),
        Some("FallbackProj".to_string())
    );

    // interface.json takes precedence over --project
    std::fs::write(
        dir.join("interface.json"),
        "// comment\n{ \"name\": \"FromInterface\" }",
    )
    .unwrap();
    assert_eq!(
        resolve_uninstall_project_name(&dir, Some("FallbackProj")),
        Some("FromInterface".to_string())
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn uninstall_cleanup_clear_credentials_without_project_returns_runtime_error() {
    let dir = make_unique_temp_dir("uninstall-missing-proj");
    let dir_str = dir.to_string_lossy().into_owned();
    let args = os_args(&[
        "Obsyc",
        "--uninstall-cleanup",
        "--install-dir",
        &dir_str,
        "--clear-credentials",
        "--no-elevation",
    ]);
    assert_eq!(
        maybe_run_maintenance_cli_from_args(&args),
        Some(EXIT_RUNTIME_ERROR)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
