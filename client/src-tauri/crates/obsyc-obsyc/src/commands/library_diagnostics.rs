//! Failure-only diagnostics; the successful framework load path does not call this module.

use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;
#[cfg(windows)]
use std::path::PathBuf;

use super::library_path::obsyc_library_filename;

#[derive(Clone, Serialize)]
pub struct FailureNotice {
    pub message: String,
    pub recovery: &'static str,
}

pub struct LoadFailure {
    pub notice: FailureNotice,
    pub details: Value,
}

/// Read `(MajorLinkerVersion, MinorLinkerVersion)` from a Windows PE binary's optional header.
#[cfg_attr(not(windows), allow(dead_code))]
fn parse_pe_linker_version(bytes: &[u8]) -> Option<(u16, u16)> {
    if bytes.len() < 0x40 || &bytes[0..2] != b"MZ" {
        return None;
    }
    let pe_offset = u32::from_le_bytes(bytes[0x3c..0x40].try_into().ok()?) as usize;
    let opt_offset = pe_offset.checked_add(24)?;
    if bytes.len() < opt_offset + 4 || &bytes[pe_offset..pe_offset + 4] != b"PE\0\0" {
        return None;
    }
    let magic = u16::from_le_bytes(bytes[opt_offset..opt_offset + 2].try_into().ok()?);
    if magic != 0x10b && magic != 0x20b {
        return None;
    }
    Some((bytes[opt_offset + 2] as u16, bytes[opt_offset + 3] as u16))
}

#[cfg(windows)]
fn pe_linker_version(path: &Path) -> Option<(u16, u16)> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut header = [0u8; 4096];
    let read = file.read(&mut header).ok()?;
    parse_pe_linker_version(&header[..read])
}

/// Microsoft's MSVC v14 binary compatibility contract requires the installed VC++ Redistributable
/// major.minor version to be at least the MSVC toolset linker version used to build the binary.
#[cfg_attr(not(windows), allow(dead_code))]
fn is_msvc_v14_outdated(installed: (u16, u16, u16, u16), required: (u16, u16)) -> bool {
    required.0 == 14 && (installed.0, installed.1) < required
}

/// 只有当前平台的框架动态库文件名（含版本化 `libX.so.N`）才算合法清单条目。
fn is_framework_library_name(name: &str) -> bool {
    if name.contains(['/', '\\', ':']) {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    #[cfg(windows)]
    return lower.strip_suffix(".dll").is_some_and(|stem| !stem.is_empty());
    #[cfg(target_os = "macos")]
    return lower
        .strip_suffix(".dylib")
        .is_some_and(|stem| !stem.is_empty());
    #[cfg(target_os = "linux")]
    return lower.strip_suffix(".so").is_some_and(|stem| !stem.is_empty())
        || lower.rsplit_once(".so.").is_some_and(|(stem, version)| {
            !stem.is_empty()
                && version
                    .split('.')
                    .all(|part| !part.is_empty() && part.chars().all(|ch| ch.is_ascii_digit()))
        });
}

fn integrity(directory: &Path) -> Value {
    let path = directory.join("integrity.json");
    let manifest = match std::fs::read(&path) {
        Ok(data) => match serde_json::from_slice::<Value>(&data) {
            Ok(value) => value,
            Err(error) => return json!({"status": "invalid", "error": error.to_string()}),
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            // Older full packages and third-party SDK directories have no inventory.
            return json!({"status": "unavailable"});
        }
        Err(error) => return json!({"status": "unreadable", "error": error.to_string()}),
    };
    let Some(files) = manifest.get("files").and_then(Value::as_object) else {
        return json!({"status": "invalid"});
    };
    if manifest["schema_version"] != 1 || !files.contains_key(obsyc_library_filename()) {
        return json!({"status": "invalid"});
    }
    // Accept only sibling library names, never paths supplied by the inventory.
    if files.iter().any(|(name, entry)| {
        !is_framework_library_name(name)
            || entry["size"].as_u64().is_none()
            || !entry["sha256"].as_str().is_some_and(|hash| {
                hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
    }) {
        return json!({"status": "invalid"});
    }
    let mut missing = Vec::new();
    let mut mismatched = Vec::new();
    let mut unreadable = Vec::new();
    for (name, expected) in files {
        let result = (|| -> std::io::Result<bool> {
            let mut file = std::fs::File::open(directory.join(name))?;
            if file.metadata()?.len() != expected["size"].as_u64().unwrap() {
                return Ok(false);
            }
            let mut hash = Sha256::new();
            let mut buffer = [0u8; 64 * 1024];
            loop {
                let read = file.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                hash.update(&buffer[..read]);
            }
            Ok(format!("{:x}", hash.finalize())
                .eq_ignore_ascii_case(expected["sha256"].as_str().unwrap()))
        })();
        match result {
            Ok(true) => {}
            Ok(false) => mismatched.push(name),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => missing.push(name),
            Err(error) => unreadable.push(json!({"file": name, "error": error.to_string()})),
        }
    }
    json!({
        "status": if missing.is_empty() && mismatched.is_empty() && unreadable.is_empty() {
            "verified"
        } else { "failed" },
        "obsycfw_version": manifest["obsycfw_version"], "checked_files": files.len(),
        "missing": missing, "mismatched": mismatched, "unreadable": unreadable,
    })
}

#[cfg(windows)]
fn dll_file_version(path: &Path) -> Option<(u16, u16, u16, u16)> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;

    #[repr(C)]
    struct VsFixedFileInfo {
        dw_signature: u32,
        dw_struc_version: u32,
        dw_file_version_ms: u32,
        dw_file_version_ls: u32,
        dw_product_version_ms: u32,
        dw_product_version_ls: u32,
        dw_file_flags_mask: u32,
        dw_file_flags: u32,
        dw_file_os: u32,
        dw_file_type: u32,
        dw_file_subtype: u32,
        dw_file_date_ms: u32,
        dw_file_date_ls: u32,
    }

    #[link(name = "version")]
    extern "system" {
        fn GetFileVersionInfoSizeW(lptstr_filename: *const u16, lpdw_handle: *mut u32) -> u32;
        fn GetFileVersionInfoW(
            lptstr_filename: *const u16,
            dw_handle: u32,
            dw_len: u32,
            lp_data: *mut c_void,
        ) -> i32;
        fn VerQueryValueW(
            p_block: *const c_void,
            lp_sub_block: *const u16,
            lplp_buffer: *mut *const c_void,
            pu_len: *mut u32,
        ) -> i32;
    }

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut handle = 0u32;
    let size = unsafe { GetFileVersionInfoSizeW(wide.as_ptr(), &mut handle) };
    if size == 0 {
        return None;
    }
    let mut buffer = vec![0u8; size as usize];
    let ok = unsafe {
        GetFileVersionInfoW(
            wide.as_ptr(),
            handle,
            size,
            buffer.as_mut_ptr() as *mut c_void,
        )
    };
    if ok == 0 {
        return None;
    }
    let sub_block: [u16; 2] = ['\\' as u16, 0];
    let mut value_ptr: *const c_void = std::ptr::null();
    let mut value_len = 0u32;
    let ok = unsafe {
        VerQueryValueW(
            buffer.as_ptr() as *const c_void,
            sub_block.as_ptr(),
            &mut value_ptr,
            &mut value_len,
        )
    };
    if ok == 0
        || value_ptr.is_null()
        || (value_len as usize) < std::mem::size_of::<VsFixedFileInfo>()
    {
        return None;
    }
    let info = unsafe { std::ptr::read_unaligned(value_ptr as *const VsFixedFileInfo) };
    if info.dw_signature != 0xfeef_04bd {
        return None;
    }
    Some((
        (info.dw_file_version_ms >> 16) as u16,
        (info.dw_file_version_ms & 0xffff) as u16,
        (info.dw_file_version_ls >> 16) as u16,
        (info.dw_file_version_ls & 0xffff) as u16,
    ))
}

#[cfg(windows)]
fn probe_vc_runtimes(directory: &Path, required_msvc: Option<(u16, u16)>) -> (Value, bool, bool) {
    let system_dir = winsafe::GetSystemDirectory().ok().map(PathBuf::from);
    let mut runtimes = Vec::new();
    let mut any_missing = false;
    let mut any_outdated = false;
    for name in [
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "msvcp140.dll",
        "msvcp140_1.dll",
        "concrt140.dll",
    ] {
        let local = directory.join(name);
        // Use the system directory only when no app-local copy is present.
        // A damaged local copy must be repaired with the full package.
        let (mut result, version_path) = if local.exists() {
            let resolved = local.canonicalize().unwrap_or(local);
            let probe = native_probe(&resolved, 0x8);
            (probe, Some(resolved))
        } else {
            let probe = native_probe(Path::new(name), 0x800);
            let sys_path = system_dir.as_ref().map(|dir| dir.join(name));
            (probe, sys_path)
        };
        if result["win32_code"] == 126 {
            any_missing = true;
        }
        if let Some(version) = version_path.as_deref().and_then(dll_file_version) {
            result["file_version"] =
                json!(format!("{}.{}.{}.{}", version.0, version.1, version.2, version.3));
            if let Some(required) = required_msvc {
                if is_msvc_v14_outdated(version, required) {
                    any_outdated = true;
                    result["outdated"] = json!(true);
                }
            }
        }
        runtimes.push(result);
    }
    (json!(runtimes), any_missing, any_outdated)
}

#[cfg(windows)]
fn probe_direct_dependencies(directory: &Path) -> Value {
    let mut probes = Vec::new();
    for name in [
        "ObsycUtils.dll",
        "onnxruntime_obs.dll",
        "opencv_world4_obs.dll",
        "fastdeploy_ppocr_obs.dll",
    ] {
        let candidate = directory.join(name);
        if candidate.is_file() {
            let resolved = candidate.canonicalize().unwrap_or(candidate);
            probes.push(native_probe(&resolved, 0x8));
        }
    }
    json!(probes)
}

#[cfg(windows)]
fn native_probe(path: &Path, flags: u32) -> Value {
    use std::error::Error;
    // Match the binding's LOAD_WITH_ALTERED_SEARCH_PATH for app-local DLLs.
    // This probe runs only after binding initialization failed; no framework API is called.
    match unsafe { libloading::os::windows::Library::load_with_flags(path, flags) } {
        Ok(library) => {
            drop(library);
            json!({"file": path, "status": "loaded"})
        }
        Err(error) => {
            let mut chain = vec![error.to_string()];
            let mut code = None;
            let mut source = error.source();
            while let Some(error) = source {
                chain.push(error.to_string());
                if let Some(error) = error.downcast_ref::<std::io::Error>() {
                    code = error.raw_os_error();
                }
                source = error.source();
            }
            json!({"file": path, "status": "failed", "win32_code": code, "error_chain": chain})
        }
    }
}

pub fn diagnose(path: Option<&Path>, error: &str) -> LoadFailure {
    let mut category = "unknown";
    let mut message = "框架加载失败，详细原因已保存到日志，可修复安装后重试。";
    let mut recovery = "retry";
    let mut details = json!({"binding_error": error});
    details["process_arch"] = json!(std::env::consts::ARCH);
    if let Some(path) = path {
        let directory = path.parent().unwrap_or_else(|| Path::new("."));
        let manifest = integrity(directory);
        let metadata = std::fs::metadata(path);
        details["file_exists"] = json!(metadata.as_ref().is_ok_and(|meta| meta.is_file()));
        if let Err(error) = &metadata {
            details["file_error"] = json!(error.to_string());
            details["file_error_code"] = json!(error.raw_os_error());
        }
        let missing = manifest["missing"]
            .as_array()
            .is_some_and(|items| !items.is_empty());
        let mismatched = manifest["mismatched"]
            .as_array()
            .is_some_and(|items| !items.is_empty());
        let unreadable = manifest["unreadable"]
            .as_array()
            .is_some_and(|items| !items.is_empty());
        let main_missing = metadata
            .as_ref()
            .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound);
        let app_dir = directory.parent().unwrap_or(directory);
        let has_patch_manifest =
            app_dir.join("changes.json").is_file() || directory.join("changes.json").is_file();
        details["integrity"] = manifest;
        if has_patch_manifest {
            details["changes_json_detected"] = json!(true);
        }
        if has_patch_manifest && (missing || main_missing) {
            category = "incremental_patch_extracted";
            message = "检测到增量更新包文件（changes.json），增量包无法直接解压运行，请改下载完整包。";
            recovery = "download_full_package";
        } else if missing || main_missing {
            category = "files_missing";
            message = "框架文件不完整，请下载完整包并解压到同一目录后重试。";
            recovery = "download_full_package";
        } else if mismatched {
            category = "files_mismatched";
            message = "框架文件与发行版本不一致，请用完整包修复安装后重试。";
            recovery = "download_full_package";
        } else if unreadable {
            category = "files_unreadable";
            message = "框架文件读取失败，请检查目录权限和安全软件隔离记录后重试。";
        } else {
            #[cfg(windows)]
            {
                let required_msvc = pe_linker_version(path);
                if let Some((maj, min)) = required_msvc {
                    details["pe_linker_version"] = json!(format!("{}.{}", maj, min));
                }
                let probe = native_probe(
                    &path.canonicalize().unwrap_or_else(|_| path.to_path_buf()),
                    0x8,
                );
                let code = probe["win32_code"].as_i64();
                details["native_probe"] = probe;
                match code {
                    Some(126) => {
                        category = "dependency_unavailable";
                        message = "框架依赖加载失败，请用完整包修复安装后重试。";
                        recovery = "download_full_package";
                        let (runtimes, any_missing, any_outdated) =
                            probe_vc_runtimes(directory, required_msvc);
                        details["vc_runtime_probes"] = runtimes;
                        if any_missing {
                            category = "vcredist_unavailable";
                            message =
                                "Microsoft Visual C++ 运行库加载失败，安装运行库后可重试。";
                            recovery = "install_vcredist";
                        } else if any_outdated {
                            category = "vcredist_outdated";
                            message = "Microsoft Visual C++ 运行库版本过旧，更新运行库并重启电脑后可重试。";
                            recovery = "install_vcredist";
                        }
                    }
                    Some(1114) | Some(127) => {
                        let (runtimes, any_missing, any_outdated) =
                            probe_vc_runtimes(directory, required_msvc);
                        details["vc_runtime_probes"] = runtimes;
                        details["dependency_probes"] = probe_direct_dependencies(directory);
                        if any_missing {
                            category = "vcredist_unavailable";
                            message =
                                "Microsoft Visual C++ 运行库加载失败，安装运行库后可重试。";
                            recovery = "install_vcredist";
                        } else if any_outdated {
                            category = "vcredist_outdated";
                            message = "Microsoft Visual C++ 运行库版本过旧，更新运行库并重启电脑后可重试。";
                            recovery = "install_vcredist";
                        } else if code == Some(1114) {
                            category = "dll_init_failed";
                            message = "框架初始化失败（错误 1114），请更新 Microsoft Visual C++ 运行库或显卡驱动，并重启电脑后重试。";
                            recovery = "retry";
                        } else {
                            category = "procedure_not_found";
                            message = "框架依赖接口不匹配（错误 127），请更新 Microsoft Visual C++ 运行库或下载完整包后重试。";
                            recovery = "download_full_package";
                        }
                    }
                    Some(193) => {
                        category = "invalid_binary";
                        message = "框架或依赖文件的格式、架构不匹配，请使用 Windows x64 完整包。";
                        recovery = "download_full_package";
                    }
                    Some(5) => {
                        category = "access_denied";
                        message = "系统拒绝访问框架文件，请检查目录权限和安全软件隔离记录后重试。";
                    }
                    Some(32) => {
                        category = "file_in_use";
                        message = "框架文件正被其他程序或安全软件占用，请关闭占用程序或稍后重试。";
                    }
                    _ => {}
                }
            }
        }
    }
    details["category"] = json!(category);
    LoadFailure {
        notice: FailureNotice {
            message: message.into(),
            recovery,
        },
        details,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        is_framework_library_name, is_msvc_v14_outdated, obsyc_library_filename,
        parse_pe_linker_version,
    };

    #[test]
    fn parses_pe32_plus_linker_version() {
        let mut header = vec![0u8; 0x120];
        header[0..2].copy_from_slice(b"MZ");
        header[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        header[0x80..0x84].copy_from_slice(b"PE\0\0");
        // Optional header starts at 0x80 + 24 = 0x98
        header[0x98..0x9a].copy_from_slice(&0x020bu16.to_le_bytes());
        header[0x9a] = 14;
        header[0x9b] = 51;
        assert_eq!(parse_pe_linker_version(&header), Some((14, 51)));
    }

    #[test]
    fn accepts_only_platform_framework_library_names() {
        assert!(is_framework_library_name(obsyc_library_filename()));
        assert!(!is_framework_library_name("../libObsycFramework.so"));
        assert!(!is_framework_library_name("sub/libObsycFramework.so"));
        #[cfg(windows)]
        {
            assert!(is_framework_library_name("ObsycUtils.dll"));
            assert!(!is_framework_library_name(".dll"));
            assert!(!is_framework_library_name("libObsycFramework.so"));
        }
        #[cfg(target_os = "linux")]
        {
            assert!(is_framework_library_name("libObsycFramework.so.5"));
            assert!(is_framework_library_name("libObsycUtils.so.5.14.2"));
            assert!(!is_framework_library_name(".so"));
            assert!(!is_framework_library_name(".so.1"));
            assert!(!is_framework_library_name("libObsycFramework.so.txt"));
            assert!(!is_framework_library_name("ObsycFramework.dll"));
        }
    }

    #[test]
    fn detects_outdated_msvc_v14_runtime() {
        assert!(is_msvc_v14_outdated((14, 38, 33135, 0), (14, 51)));
        assert!(is_msvc_v14_outdated((14, 44, 35112, 0), (14, 51)));
        assert!(!is_msvc_v14_outdated((14, 51, 36247, 0), (14, 51)));
        assert!(!is_msvc_v14_outdated((14, 52, 0, 0), (14, 51)));
        assert!(!is_msvc_v14_outdated((14, 38, 0, 0), (15, 0)));
    }

    #[cfg(windows)]
    #[test]
    fn reads_local_system_vc_runtime_version() {
        let sys_dir = winsafe::GetSystemDirectory().unwrap();
        let msvcp = std::path::PathBuf::from(sys_dir).join("msvcp140.dll");
        if msvcp.is_file() {
            let ver = super::dll_file_version(&msvcp).expect("expected valid VS_FIXEDFILEINFO");
            assert_eq!(ver.0, 14);
        }
    }
}
