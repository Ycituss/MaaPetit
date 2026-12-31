#![forbid(unsafe_code)]

use super::*;

/// 自启动计划任务名最大字符数（含 `MXU-` 前缀），远低于 Windows 任务目录路径上限并防止滥用。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) const MAX_AUTOSTART_TASK_NAME_CHARS: usize = 128;

/// 校验自启动计划任务名是否安全：
/// 禁止空串/空白、首尾空白、前导 `-`、超长名称、`\`、`/`、`..`、末尾 `.`、空字节/控制字符
/// 及 Windows 任务名非法字符（`:`、`*`、`?`、`"`、`<`、`>`、`|`）。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn validate_autostart_task_name(name: &str) -> Result<(), String> {
    if name.chars().any(char::is_control) {
        return Err("自启动任务名不能包含空字节或控制字符".to_string());
    }
    if name.trim().is_empty() {
        return Err("自启动任务名不能为空或纯空白".to_string());
    }
    if name.trim() != name {
        return Err("自启动任务名不能包含首尾空白字符".to_string());
    }
    if name.starts_with('-') {
        return Err("自启动任务名不能以 '-' 开头".to_string());
    }
    let char_count = name.chars().count();
    if char_count > MAX_AUTOSTART_TASK_NAME_CHARS {
        return Err(format!(
            "自启动任务名长度 {char_count} 超过上限 {MAX_AUTOSTART_TASK_NAME_CHARS} 字符"
        ));
    }
    if name.contains("..") || name.ends_with('.') {
        return Err("自启动任务名不能包含 '..' 或以 '.' 结尾".to_string());
    }
    for ch in name.chars() {
        if matches!(ch, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
            return Err(format!("自启动任务名包含非法字符 '{ch}'"));
        }
    }
    Ok(())
}

/// 统一生成并校验自启动计划任务名：空或纯空格后缀回退 `"MXU"`，否则 `"MXU-<trimmed>"`。
///
/// 在 trim 前先拦截空字节、控制字符与超长后缀，避免 `"\n"` / `"\0"` 等输入静默回退为 `"MXU"`。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn autostart_task_name(suffix: Option<&str>) -> Result<String, String> {
    let candidate = match suffix {
        None => "MXU".to_string(),
        Some(raw) => {
            if raw.chars().any(char::is_control) {
                return Err("自启动任务名后缀不能包含空字节或控制字符".to_string());
            }
            if raw.chars().count() > MAX_AUTOSTART_TASK_NAME_CHARS {
                return Err(format!(
                    "自启动任务名后缀长度超过上限 {MAX_AUTOSTART_TASK_NAME_CHARS} 字符"
                ));
            }
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                "MXU".to_string()
            } else {
                format!("MXU-{trimmed}")
            }
        }
    };
    validate_autostart_task_name(&candidate)?;
    Ok(candidate)
}

/// 构造 `schtasks /create /tr` 命令行，拒绝含空字节、控制字符或双引号的路径，
/// 并按 Windows 参数规则安全加引号，防止命令行参数边界注入。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn build_schtask_tr_command(exe_path: &Path) -> Result<String, String> {
    let exe = exe_path.to_string_lossy();
    if exe.chars().any(|ch| ch.is_control() || ch == '"') {
        return Err("程序路径包含非法控制字符或引号，拒绝创建自启动计划任务".to_string());
    }
    let trimmed = exe.trim();
    if trimmed.is_empty() {
        return Err("程序路径为空，拒绝创建自启动计划任务".to_string());
    }
    Ok(format!("{} --autostart", quote_windows_arg(trimmed)))
}

/// 解析 `%SystemRoot%\System32\schtasks.exe` 绝对路径，防止便携目录或当前工作目录中的同名程序劫持。
#[cfg(windows)]
fn schtasks_executable() -> PathBuf {
    if let Some(system_root) = std::env::var_os("SystemRoot")
        .or_else(|| std::env::var_os("WINDIR"))
        .filter(|v| !v.is_empty())
    {
        let candidate = PathBuf::from(system_root)
            .join("System32")
            .join("schtasks.exe");
        if !is_unsafe_install_dir(&candidate) && candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("schtasks.exe")
}

/// 判断注册表 Run 值名或计划任务名是否属于 MXU 命名空间（`MXU` 或 `MXU-*`，大小写不敏感）。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn is_mxu_autostart_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower == "mxu" || lower.starts_with("mxu-")
}

/// 规范化 Windows 路径（剥离外层双引号、`\\?\` 前缀、统一 `\` 分隔符、去冗余尾部 `\`、转小写）。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn normalize_windows_path(raw: &str) -> String {
    let mut s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s = &s[1..s.len() - 1];
        s = s.trim();
    }
    if s.is_empty() {
        return String::new();
    }
    let normalized_slash = s.replace('/', "\\");
    let stripped = if let Some(rest) = normalized_slash
        .strip_prefix(r"\\?\UNC\")
        .or_else(|| normalized_slash.strip_prefix(r"\\?\unc\"))
    {
        format!(r"\\{rest}")
    } else if let Some(rest) = normalized_slash.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        normalized_slash
    };

    let mut out = stripped;
    while out.ends_with('\\') {
        // 保留盘符根目录如 C:\
        let bytes = out.as_bytes();
        if bytes.len() == 3 && bytes[1] == b':' && bytes[2] == b'\\' {
            break;
        }
        out.pop();
    }
    out.to_ascii_lowercase()
}

/// 从命令行字符串（如 `"C:\Program Files\Obsyc\Obsyc.exe" --autostart`）中提取可执行文件路径。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn extract_executable_from_command(cmd: &str) -> String {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(after_quote) = trimmed.strip_prefix('"') {
        if let Some(end_idx) = after_quote.find('"') {
            return after_quote[..end_idx].to_string();
        }
        return after_quote.to_string();
    }

    // 未加引号时：优先定位 `.exe` 边界（兼容含空格的未加引号安装目录）
    let lower = trimmed.to_ascii_lowercase();
    let mut search_start = 0;
    while let Some(rel) = lower[search_start..].find(".exe") {
        let end = search_start + rel + 4;
        let next_byte = trimmed.as_bytes().get(end);
        if next_byte.is_none() || next_byte.is_some_and(|b| b.is_ascii_whitespace()) {
            return trimmed[..end].to_string();
        }
        search_start = end;
    }

    trimmed
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .to_string()
}

/// 严格按目录边界判断候选路径是否归属于 `install_dir`（防止 `C:\Obsyc` 误匹配 `C:\Obsyc2`）。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn path_belongs_to_install_dir(candidate_path: &str, install_dir: &str) -> bool {
    let cand = normalize_windows_path(candidate_path);
    let dir = normalize_windows_path(install_dir);
    if cand.is_empty() || dir.is_empty() {
        return false;
    }
    if cand == dir {
        return true;
    }
    if dir.ends_with('\\') {
        cand.starts_with(&dir)
    } else {
        cand.starts_with(&dir) && cand.as_bytes().get(dir.len()) == Some(&b'\\')
    }
}

/// 解码 XML 常见实体（命名实体与十进制/十六进制数字字符引用）。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn decode_xml_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp_idx) = rest.find('&') {
        out.push_str(&rest[..amp_idx]);
        let after_amp = &rest[amp_idx + 1..];
        if let Some(semi_idx) = after_amp.find(';') {
            let entity = &after_amp[..semi_idx];
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => {
                    entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                }
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                rest = &after_amp[semi_idx + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after_amp;
    }
    out.push_str(rest);
    out
}

/// 从任务计划程序导出的 XML 中提取所有 `<Command>...</Command>` 文本并解码 XML 实体。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn extract_xml_commands(xml: &str) -> Vec<String> {
    let Ok(re) = regex::Regex::new(
        r"(?is)<\s*(?:[A-Za-z0-9_]+:)?Command\b[^>]*>(.*?)</\s*(?:[A-Za-z0-9_]+:)?Command\s*>",
    ) else {
        return Vec::new();
    };
    re.captures_iter(xml)
        .filter_map(|cap| cap.get(1).map(|m| decode_xml_entities(m.as_str().trim())))
        .filter(|s| !s.is_empty())
        .collect()
}

/// 按 Windows `CommandLineToArgvW` 规则对单个参数加引号转义（含引号前及末尾连续 `\` 翻倍）。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn quote_windows_arg(arg: &str) -> String {
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => {
                backslashes += 1;
            }
            '"' => {
                for _ in 0..(backslashes * 2 + 1) {
                    out.push('\\');
                }
                backslashes = 0;
                out.push('"');
            }
            _ => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                backslashes = 0;
                out.push(ch);
            }
        }
    }
    for _ in 0..(backslashes * 2) {
        out.push('\\');
    }
    out.push('"');
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) struct TaskMigrationSnapshot {
    pub(super) enabled: bool,
    pub(super) has_interactive: bool,
    pub(super) has_delay_30s: bool,
    pub(super) points_to_current_exe: bool,
    pub(super) points_to_current_dir: bool,
    pub(super) target_exe_missing_on_disk: bool,
}

/// 判断是否应将旧版 `MXU` 任务迁移至 `MXU-<project>`（防便携版劫持健康主安装）。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn should_migrate_legacy_mxu_task(
    target_name: &str,
    legacy: Option<&TaskMigrationSnapshot>,
    target: Option<&TaskMigrationSnapshot>,
) -> bool {
    if target_name == "MXU" {
        return false;
    }
    let Some(legacy) = legacy else {
        return false;
    };
    if !legacy.enabled {
        return false;
    }
    if !(legacy.points_to_current_dir || legacy.target_exe_missing_on_disk) {
        return false;
    }
    match target {
        None => true,
        Some(existing) => existing.points_to_current_exe || existing.target_exe_missing_on_disk,
    }
}

/// 判断既有目标自启任务是否需要刷新配置（绝不静默劫持健康的其他安装目录任务）。
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn should_refresh_target_task(target: Option<&TaskMigrationSnapshot>) -> bool {
    let Some(target) = target else {
        return false;
    };
    if !target.enabled {
        return false;
    }
    if target.target_exe_missing_on_disk {
        return true;
    }
    target.points_to_current_exe && !(target.has_interactive && target.has_delay_30s)
}

/// 自动迁移旧版注册表自启动与旧版 `MXU` 计划任务到 `MXU-<project>`。
///
/// 整体计划任务操作均在管理员权限下执行，且严格校验目标路径归属，防止便携版劫持主安装自启任务。
#[cfg(windows)]
pub fn migrate_legacy_autostart(project_name: Option<&str>) {
    use std::os::windows::process::CommandExt;

    if !is_elevated() {
        warn!("跳过旧版自启动迁移：当前进程未以管理员权限运行");
        return;
    }

    let Ok(current_exe) = std::env::current_exe() else {
        warn!("跳过旧版自启动迁移：无法获取当前可执行文件路径");
        return;
    };
    let Some(current_dir) = current_exe.parent() else {
        warn!("跳过旧版自启动迁移：无法获取当前安装目录");
        return;
    };

    let target_name = match autostart_task_name(project_name) {
        Ok(name) => name,
        Err(err) => {
            warn!("跳过旧版自启动迁移：自启动任务名非法: {}", err);
            return;
        }
    };

    let current_dir_str = current_dir.to_string_lossy();
    if has_owned_legacy_registry_autostart(&current_dir_str)
        && create_schtask_autostart(project_name).is_ok()
    {
        let _ = cleanup_hkcu_run_keys_for_install_dir(&current_dir_str);
    }

    let legacy_snapshot = inspect_schtask_snapshot("MXU", &current_exe, current_dir);
    let target_snapshot = if target_name == "MXU" {
        legacy_snapshot.clone()
    } else {
        inspect_schtask_snapshot(&target_name, &current_exe, current_dir)
    };

    if should_migrate_legacy_mxu_task(
        &target_name,
        legacy_snapshot.as_ref(),
        target_snapshot.as_ref(),
    ) {
        match create_schtask_autostart(project_name) {
            Ok(()) => {
                let _ = std::process::Command::new(schtasks_executable())
                    .args(["/delete", "/tn", "MXU", "/f"])
                    .creation_flags(CREATE_NO_WINDOW)
                    .output();
            }
            Err(err) => {
                warn!("迁移旧版 MXU 计划任务至 {} 失败: {}", target_name, err);
            }
        }
        return;
    }

    if should_refresh_target_task(target_snapshot.as_ref()) {
        if let Err(err) = create_schtask_autostart(project_name) {
            warn!("重建自启动计划任务 {} 失败: {}", target_name, err);
        }
    }
}

#[cfg(windows)]
fn create_schtask_autostart(suffix: Option<&str>) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    let task_name = autostart_task_name(suffix)?;
    let exe_path = std::env::current_exe().map_err(|e| format!("获取程序路径失败: {}", e))?;
    let tr_arg = build_schtask_tr_command(&exe_path)?;
    let output = std::process::Command::new(schtasks_executable())
        .args([
            "/create", "/tn", &task_name, "/tr", &tr_arg, "/sc", "onlogon",
            // 登录后延迟 30 秒再启动，降低桌面会话尚未完全就绪时的白屏/卡死概率
            "/delay", "0000:30",
            // 强制交互式运行，确保进程绑定到用户桌面会话，避免登录早期会话未就绪导致 WebView 白屏
            "/it", "/rl", "highest", "/f",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("执行 schtasks 失败: {}", e))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("创建计划任务失败: {}", stderr));
    }
    Ok(())
}

/// 清理旧版注册表自启动条目（tauri-plugin-autostart 遗留）
#[cfg(windows)]
fn remove_legacy_registry_autostart() {
    use winsafe::co::{KEY, REG_OPTION};
    use winsafe::HKEY;

    let key_result = HKEY::CURRENT_USER.RegOpenKeyEx(
        Some(r"Software\Microsoft\Windows\CurrentVersion\Run"),
        REG_OPTION::NoValue,
        KEY::SET_VALUE | KEY::QUERY_VALUE,
    );

    if let Ok(key) = key_result {
        for name in &["mxu", "MXU"] {
            let _ = key.RegDeleteValue(Some(name));
        }
    }
}

/// 检查旧版注册表中是否存在指向当前安装目录的自启动条目（防止便携版劫持主安装）
#[cfg(windows)]
fn has_owned_legacy_registry_autostart(install_dir: &str) -> bool {
    use winsafe::co::{KEY, REG_OPTION};
    use winsafe::{RegistryValue, HKEY};

    let Ok(key) = HKEY::CURRENT_USER.RegOpenKeyEx(
        Some(r"Software\Microsoft\Windows\CurrentVersion\Run"),
        REG_OPTION::NoValue,
        KEY::QUERY_VALUE,
    ) else {
        return false;
    };

    ["mxu", "MXU"]
        .iter()
        .any(|name| match key.RegQueryValueEx(Some(name)) {
            Ok(RegistryValue::Sz(cmd)) | Ok(RegistryValue::ExpandSz(cmd)) => {
                let exe = extract_executable_from_command(&cmd);
                path_belongs_to_install_dir(&exe, install_dir)
            }
            _ => false,
        })
}

/// 检查旧版注册表中是否存在自启动条目
#[cfg(windows)]
fn has_legacy_registry_autostart() -> bool {
    use winsafe::co::{KEY, REG_OPTION};
    use winsafe::HKEY;

    let key_result = HKEY::CURRENT_USER.RegOpenKeyEx(
        Some(r"Software\Microsoft\Windows\CurrentVersion\Run"),
        REG_OPTION::NoValue,
        KEY::QUERY_VALUE,
    );
    if let Ok(key) = key_result {
        ["mxu", "MXU"]
            .iter()
            .any(|name| key.RegQueryValueEx(Some(name)).is_ok())
    } else {
        false
    }
}

/// 通过 Windows 任务计划程序启用开机自启动（以最高权限运行，避免 UAC 弹窗）
pub fn autostart_enable(suffix: Option<String>) -> Result<(), String> {
    #[cfg(windows)]
    {
        create_schtask_autostart(suffix.as_deref())?;
        remove_legacy_registry_autostart();
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = suffix;
        Err("此功能仅在 Windows 上可用".to_string())
    }
}

/// 通过 Windows 任务计划程序禁用开机自启动
pub fn autostart_disable(suffix: Option<String>) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let task_name = autostart_task_name(suffix.as_deref())?;
        let _ = std::process::Command::new(schtasks_executable())
            .args(["/delete", "/tn", &task_name, "/f"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|e| format!("执行 schtasks 失败: {}", e))?;
        // 清理旧版注册表条目
        remove_legacy_registry_autostart();
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = suffix;
        Err("此功能仅在 Windows 上可用".to_string())
    }
}

/// 查询是否存在自启动（任务计划程序或旧版注册表）
pub fn autostart_is_enabled(suffix: Option<String>) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let Ok(task_name) = autostart_task_name(suffix.as_deref()) else {
            warn!("忽略非法的自启动任务名查询参数");
            return false;
        };
        let schtask = std::process::Command::new(schtasks_executable())
            .args(["/query", "/tn", &task_name])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        schtask || has_legacy_registry_autostart()
    }
    #[cfg(not(windows))]
    {
        let _ = suffix;
        false
    }
}
