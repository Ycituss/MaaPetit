use super::{
    collect_debug_subdir_files, collect_recent_collection_files, has_extension, is_obsycfw_log_path,
    redact_sensitive_config, sort_newest_first, Candidate, ExportEntry, TempExportDir,
};
use serde_json::Value;
use std::{
    fs,
    io::{self, BufReader, BufWriter, Read},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

const MAX_RECORD: u64 = 1024 * 1024;

fn read_json(path: &Path) -> io::Result<Value> {
    if path.is_symlink() || !path.is_file() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(MAX_RECORD + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_RECORD {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(serde_json::from_slice(
        bytes.strip_prefix(&[239, 187, 191]).unwrap_or(&bytes),
    )?)
}

mod filter;
mod screenshots;
use filter::Filter;

pub(super) struct PublicExport {
    temp: TempExportDir,
    filter: Filter,
    excluded: usize,
    failed: usize,
    screenshots: screenshots::Screenshots,
}

impl PublicExport {
    pub(super) fn new(data: &Path) -> Result<Self, String> {
        let config = data.join("config");
        let filter = Filter::new(&config)?;
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let path = loop {
            let serial = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("mxu-export-{}-{serial}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => break path,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(_) => return Err("无法创建导出临时目录".into()),
            }
        };
        Ok(Self {
            temp: TempExportDir(path),
            filter,
            excluded: 0,
            failed: 0,
            screenshots: screenshots::Screenshots::default(),
        })
    }

    pub(super) fn stage_screenshots(&mut self) -> Vec<ExportEntry> {
        self.screenshots.stage(&self.temp.0)
    }

    pub(super) fn manifest(&self, raw: &str) -> String {
        let mut result = raw
            .lines()
            .map(|line| self.filter.line(line))
            .collect::<Vec<_>>()
            .join("\n");
        result.push_str(&format!(
            "\nExcluded by policy (debug/collection): {}\nInvalid or unreadable: {}\nConfig: allowlisted fields only. Dumps excluded.\nScreenshots skipped before budgeting: {}\nIncluded screenshots have UID-region masks. Check for other personal information before sharing.\n",
            self.excluded, self.failed, self.screenshots.skipped()
        ));
        result
    }

    fn stage(&self, path: &Path, name: String) -> io::Result<ExportEntry> {
        let dest = self.temp.0.join(name.replace('/', "_"));
        let file = fs::File::create_new(&dest)?;
        if has_extension(path, &["log"]) {
            let source = fs::File::open(path)?;
            let size = source.metadata()?.len();
            self.filter
                .log(BufReader::new(source.take(size)), BufWriter::new(file))?;
        } else {
            let mut value = read_json(path)?;
            redact_sensitive_config(&mut value);
            let mut out = serde_json::Map::new();
            if name == "config/settings.json" {
                if let Some(channel @ ("alpha" | "beta" | "stable")) = value
                    .pointer("/settings/mirrorChyan/channel")
                    .and_then(Value::as_str)
                {
                    out.insert("channel".into(), channel.into());
                }
            } else {
                for key in ["stage", "frame_source", "image_status"] {
                    if let Some(s) = value[key].as_str().filter(|s| {
                        s.len() <= 100 && s.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_')
                    }) {
                        out.insert(key.into(), self.filter.line(s).into());
                    }
                }
                if let Some(reason) = value["reason"].as_str() {
                    let clean = self.filter.line(reason);
                    out.insert(
                        "reason".into(),
                        clean.chars().take(256).collect::<String>().into(),
                    );
                }
                if let Some(time) = value["time"]
                    .as_str()
                    .and_then(|t| chrono::DateTime::parse_from_rfc3339(t).ok())
                {
                    out.insert("time".into(), time.to_rfc3339().into());
                }
                if let Some(changed) = value["focus_changed"].as_bool() {
                    out.insert("focus_changed".into(), changed.into());
                }
            }
            if out.is_empty() {
                return Err(io::ErrorKind::InvalidData.into());
            }
            serde_json::to_writer(file, &out)?;
        }
        Ok(ExportEntry {
            source_path: dest,
            archive_name: name,
        })
    }

    pub(super) fn collect(
        &mut self,
        data: &Path,
    ) -> Result<(Vec<ExportEntry>, Vec<ExportEntry>), String> {
        let debug = data.join("debug");
        if debug.is_symlink() {
            return Err("无效日志目录".into());
        }
        let mut files =
            collect_debug_subdir_files(&debug, &["log", "json", "dmp", "png", "jpg", "jpeg"])?;
        for entry in fs::read_dir(&debug)
            .map_err(|_| "读取日志目录失败")?
            .flatten()
        {
            if entry.file_type().is_ok_and(|t| t.is_file()) {
                files.push(Candidate {
                    source_path: entry.path(),
                    relative_name: String::new(),
                });
            }
        }
        if !data.join("logs").is_symlink() {
            files.extend(collect_recent_collection_files(data)?);
        }
        sort_newest_first(&mut files);
        let mut logs = Vec::new();
        let mut context = Vec::new();
        // Never enumerate config: account registries, web devices and all current
        // and future fishing ledgers stay outside the candidate set.
        let config = data.join("config");
        let settings = config.join("mxu-Obsyc.json");
        if !config.is_symlink() && settings.is_file() {
            match self.stage(&settings, "config/settings.json".into()) {
                Ok(entry) => context.push(entry),
                Err(_) => self.failed += 1,
            }
        }
        for (i, src) in files.into_iter().enumerate() {
            let path = &src.source_path;
            let (name, target) = if is_obsycfw_log_path(path) {
                let prefix = if src.relative_name.starts_with("agent/") {
                    "agent/"
                } else {
                    ""
                };
                (format!("{prefix}obsycfw-{i}.log"), &mut logs)
            } else if has_extension(path, &["log"]) {
                (format!("logs/{i}.log"), &mut context)
            } else if src.relative_name.starts_with("on_error/") && has_extension(path, &["json"]) {
                (format!("on_error/{i}.json"), &mut context)
            } else {
                if has_extension(path, &["png", "jpg", "jpeg"]) {
                    self.screenshots.consider(src);
                } else {
                    self.excluded += 1;
                }
                continue;
            };
            match self.stage(path, name) {
                Ok(entry) => target.push(entry),
                Err(_) => self.failed += 1,
            }
        }
        Ok((logs, context))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BudgetedZip, LogFit, MAX_ARCHIVE_BYTES};
    use super::*;
    use std::io::{Cursor, Write};

    #[test]
    fn public_zip_has_no_raw_paths_account_data_or_untrusted_attachments() {
        let dir = std::env::temp_dir().join(format!("public-zip-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let _cleanup = TempExportDir(dir.clone());
        for sub in [
            "config/fishing_stats/CN",
            "debug/on_error",
            "debug/agent",
            "debug/123456789",
            "logs/wardrobe/123456789",
        ] {
            fs::create_dir_all(dir.join(sub)).unwrap();
        }
        for path in [
            "config/fishing_stats/CN/123456789.json",
            "config/fishing_stats/CN/123456789.new-catches-backup.json",
            "config/web-devices.json",
            "config/unreviewed.json",
            "debug/unknown.json",
            "debug/a.dmp",
            "debug/on_error/a.png",
            "debug/on_error/a.JPG",
            "logs/wardrobe/123456789/image.jpeg",
        ] {
            fs::write(dir.join(path), "private").unwrap();
        }
        fs::write(
            dir.join("config/account_state.json"),
            r#"{"accounts":{"CN:456789":{}},"current_uid":"CN:123456789"}"#,
        )
        .unwrap();
        fs::write(
            dir.join("config/mxu-Obsyc.json"),
            r#"{"settings":{"mirrorChyan":{"channel":"beta","token":"private"}},"private":true}"#,
        )
        .unwrap();
        fs::write(
            dir.join("debug/on_error/123456789.json"),
            r#"{"stage":"action_failed","private":"private","123456789":"private"}"#,
        )
        .unwrap();
        fs::write(dir.join("debug/on_error/bad.json"), "{private").unwrap();
        fs::write(dir.join("debug/invalid.log"), b"token=private\n\xff after").unwrap();
        let original = "normal 404 x456789x UID: 78901 CN:123456789\ntoken=private";
        fs::write(dir.join("debug/123456789/a.log"), original).unwrap();
        fs::write(dir.join("debug/agent/obsycfw-123456789.log"), "agent OK").unwrap();
        let mut export = PublicExport::new(&dir).unwrap();
        let (logs, context) = export.collect(&dir).unwrap();
        assert!(export.stage_screenshots().is_empty());
        let mut bytes = Cursor::new(Vec::new());
        let mut zip = BudgetedZip::new(&mut bytes);
        let retry = zip.add_entries(context, 1);
        assert_eq!(retry.len(), 4);
        assert!(zip.add_entries(retry, MAX_ARCHIVE_BYTES).is_empty());
        assert!(matches!(
            zip.add_log_or_tail(&logs[0], MAX_ARCHIVE_BYTES),
            LogFit::Whole
        ));
        zip.finish(&export.manifest("UID: 78901 x456789x")).unwrap();
        let mut archive = zip::ZipArchive::new(bytes).unwrap();
        let mut all = String::new();
        for i in 0..archive.len() {
            let mut entry = archive.by_index(i).unwrap();
            all.push_str(entry.name());
            entry.read_to_string(&mut all).unwrap();
        }
        assert_eq!(archive.len(), 6);
        for forbidden in [
            "123456789",
            "456789",
            "78901",
            "private",
            ".png",
            ".jpg",
            ".jpeg",
            ".dmp",
        ] {
            assert!(!all.contains(forbidden), "{forbidden}");
        }
        for expected in [
            "agent OK",
            "normal 404",
            "action_failed",
            "beta",
            "� after",
            "Invalid or unreadable: 1",
        ] {
            assert!(all.contains(expected), "{expected}");
        }
        assert_eq!(
            fs::read_to_string(dir.join("debug/123456789/a.log")).unwrap(),
            original
        );
    }

    #[test]
    fn paths_are_removed_from_logs_and_manifest_without_losing_the_event() {
        let export = PublicExport::new(Path::new("missing-data")).unwrap();
        for path in [
            r"D:\私人目录\project name\foo",
            r#"e:\\private dir\\a/b"#,
            r"C:/private dir\file",
            r"\\server\share\data",
            r"\\?\C:\private",
            r"//server/share",
            "file:///Users/private/test",
            "/var/tmp/private file",
        ] {
            let line = format!("error 404 UID: 12345 \"{path}\"");
            let expected = "error 404 [UID] \"[PATH]\"";
            assert_eq!(export.filter.line(&line), expected);
            assert!(export.manifest(&line).starts_with(expected));
        }
        for safe in [
            "version 0.2.6-beta.9",
            "resource/data/test.json",
            "21:02:03 ok",
        ] {
            assert_eq!(export.filter.line(safe), safe);
        }
    }

    #[test]
    fn device_and_network_records_are_private_in_logs_and_manifest() {
        let export = PublicExport::new(Path::new("missing-data")).unwrap();
        for line in [
            "匿名机器 ID (Sentry user.id) = hidden",
            "machine_id: private",
        ] {
            assert_eq!(export.filter.line(line), "[MACHINE_ID]");
        }
        for line in [
            "connecting to 203.0.113.42:443",
            "127.0.0.1:3128",
            "系统代理已启用",
            "https://example.org/docs",
            "pooling idle connection for hidden",
            "[::1]:1234",
            "fe80::12%7",
            "[2001:db8:1:2:3:4:5:6]:443",
            "AA:BB:CC:DD:EE:FF",
            "localhost",
            "host=private",
            "router.lan",
            "workstation:8080",
        ] {
            let mut clean = Vec::new();
            export
                .filter
                .log(
                    BufReader::with_capacity(2, io::Cursor::new(line)),
                    &mut clean,
                )
                .unwrap();
            assert_eq!(clean, b"[NETWORK]\n", "{line}");
            assert!(export.manifest(line).starts_with("[NETWORK]"));
        }
        assert_eq!(
            export.filter.line("https://example.org/?token=test"),
            "[NETWORK]"
        );
        assert_eq!(
            export.filter.line("[21:45:00] app::core error 404"),
            "[21:45:00] app::core error 404"
        );
    }

    #[test]
    fn notification_export_retains_evidence_and_drops_legacy_handles() {
        let export = PublicExport::new(Path::new("missing-data")).unwrap();
        let input = concat!(
            "notification_blocked_sealed_secret channel_id=private-binding kind=private.example\n",
            "notification_delivery channel_index=0 evidence=",
            r#"{"status":"partial","acceptedSegments":1,"safeErrorCode":"qq_rejected"}"#,
        );
        let mut output = Vec::new();
        export.filter.log(Cursor::new(input), &mut output).unwrap();
        let line = String::from_utf8(output).unwrap();
        assert!(!line.contains("private"));
        for field in ["partial", "acceptedSegments", "qq_rejected"] {
            assert!(line.contains(field));
        }
    }

    #[test]
    fn structured_and_embedded_json_preserve_framework_ids() {
        let export = PublicExport::new(Path::new("missing-data")).unwrap();
        let filter = &export.filter;
        let pretty = r#"{
  "pwd": "hidden",
  "task_id": 123456789
}
"#;
        let mut result = Vec::new();
        filter.log(Cursor::new(pretty), &mut result).unwrap();
        let parsed: Value = serde_json::from_slice(&result).unwrap();
        assert_eq!(parsed["task_id"], 123456789);
        assert_eq!(parsed["pwd"], "[REDACTED]");
        let raw = r#"{"task_id":123456789,"reco_id":891011121,"uuid":"123456789","node_id":18446744073709551614,"nested":[{"pwd":"hidden","session_id":"hidden","uid":12345678,"server":"hidden","message":"HTTP 403"}],"CN:77889911":"test"}"#;
        for (prefix, suffix) in [("", ""), ("[INFO] [req=", "] status 404")] {
            let clean = filter.line(&format!("{prefix}{raw}{suffix}"));
            assert!(!clean.contains("hidden") && !clean.contains("77889911"));
            let v: Value = serde_json::from_str(
                clean
                    .strip_prefix(prefix)
                    .unwrap()
                    .strip_suffix(suffix)
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(v["task_id"], 123456789);
            assert_eq!(v["uuid"], "123456789");
            assert_eq!(v["reco_id"], 891011121);
            assert_eq!(v["node_id"], u64::MAX - 1);
            assert_eq!(v["nested"][0]["uid"], "[UID]");
            assert_eq!(v["nested"][0]["message"], "HTTP 403");
        }
    }

    #[test]
    fn redacts_values_without_swallowing_faults() {
        let export = PublicExport::new(Path::new("missing-data")).unwrap();
        let filter = &export.filter;
        for line in [
            "pwd=hidden",
            "session_id=hidden",
            "ghp_hidden0123456789",
            "github_pat_hidden0123456789",
            "path:/opt/hidden/file",
            "server=mybox.hidden.net",
            "端口 4567 已被占用",
            "user@hidden.invalid",
            "token=hidden",
            "api_key=hidden",
        ] {
            let result = filter.line(line);
            assert!(
                !result.contains("hidden") && !result.contains("4567"),
                "{result}"
            );
        }
        for safe in [
            "HDR 代理连接预热截屏失败，将在后续采集中重试",
            "webhook send failed: HTTP 403",
            "task failed HRESULT=2147942405",
            "job 1234567890123",
            "2026-12-17 21:45:03 error 404",
        ] {
            assert_eq!(filter.line(safe), safe);
        }
        assert_eq!(
            filter.line("download https://example.org/x HTTP 429 retry later"),
            "download [NETWORK] HTTP 429 retry later"
        );
        assert_eq!(
            filter.line(r"read C:\private dir\log.txt failed: permission denied"),
            "read [PATH] failed: permission denied"
        );
        assert_eq!(
            filter.line(&format!("sha256 mismatch: {}", "a1".repeat(32))),
            "sha256 mismatch: [HASH]"
        );
    }

    #[test]
    fn window_candidates_keep_geometry_without_the_title() {
        let export = PublicExport::new(Path::new("missing-data")).unwrap();
        let clean = export.filter.line(r#"near_misses=[0x12(class="hidden", title="hidden \" {} file", vis=true, client=800x600)]"#);
        assert_eq!(
            clean,
            r#"near_misses=[0x12(class="[WINDOW]", title="[WINDOW]", vis=true, client=800x600)]"#
        );
    }

    #[test]
    fn account_state_and_framework_ids_can_coexist() {
        let export = PublicExport::new(Path::new("missing-data")).unwrap();
        let config = &export.temp.0;
        let registry = config.join("account_state.json");
        fs::write(
            &registry,
            r#"{"accounts":{"CN:404":{}},"current_uid":"CN:123456789"}"#,
        )
        .unwrap();
        let filter = Filter::new(config).unwrap();
        assert_eq!(
            filter.line("404 1234567890 x123456789x"),
            "404 1234567890 x[UID]x"
        );
        fs::write(&registry, "{").unwrap();
        for filter in [filter, Filter::new(config).unwrap()] {
            let clean = filter.line(r#"{"task_id":123456789,"reco_id":123456789,"node_id":123456789,"other":123456789}"#);
            let v: Value = serde_json::from_str(&clean).unwrap();
            for key in ["task_id", "reco_id", "node_id"] {
                assert_eq!(v[key], 123456789);
            }
            assert_eq!(v["other"], "[UID]");
        }
    }

    #[test]
    fn malformed_records_keep_surrounding_events() {
        let export = PublicExport::new(Path::new("missing-data")).unwrap();
        let mut out = Vec::new();
        export
            .filter
            .log(
                BufReader::with_capacity(
                    2,
                    Cursor::new(
                        b"before\n{\ntoken=private\n}\n\xff after\n[\n  {\"pwd\":\"private\"},\n",
                    ),
                ),
                &mut out,
            )
            .unwrap();
        let clean = String::from_utf8(out).unwrap();
        assert!(clean.contains("before") && clean.contains("after") && !clean.contains("private"));
    }

    #[test]
    fn incident_reason_and_time_are_sanitized() {
        let export = PublicExport::new(Path::new("missing-data")).unwrap();
        let path = export.temp.0.join("incident.json");
        fs::write(&path, r#"{"time":"2026-12-18T09:12:16.123+08:00","reason":"动作返回失败 token=private HTTP 403"}"#).unwrap();
        let entry = export.stage(&path, "on_error/1.json".into()).unwrap();
        let v = read_json(&entry.source_path).unwrap();
        assert_eq!(v["reason"], "动作返回失败 [REDACTED] HTTP 403");
        assert_eq!(v["time"], "2026-12-18T09:12:16.123+08:00");
    }

    #[test]
    fn parallel_exports_use_distinct_snapshots() {
        std::thread::scope(|scope| {
            let make = || PublicExport::new(Path::new("missing-data")).unwrap();
            let first = scope.spawn(make);
            let second = make();
            let first = first.join().unwrap();
            assert_ne!(first.temp.0, second.temp.0);
            drop(first);
            assert!(second.temp.0.is_dir());
        });
    }

    #[test]
    fn split_records_and_tail_are_cleaned_before_budgeting() {
        let export = PublicExport::new(Path::new("missing-data")).unwrap();
        let filter = &export.filter;
        let mut result = Vec::new();
        filter
            .log(
                BufReader::with_capacity(2, Cursor::new("UID: 123456\nCN:987654321\nok")),
                &mut result,
            )
            .unwrap();
        assert_eq!(result, b"[UID]\n[UID]\nok\n");
        assert!(filter
            .log(Cursor::new(vec![b'x'; MAX_RECORD as usize + 1]), io::sink())
            .is_err());
        let path = export.temp.0.join("original.log");
        let mut file = BufWriter::new(fs::File::create(&path).unwrap());
        for i in 0..60000u64 {
            writeln!(
                file,
                "{:016x} UID: 123456789",
                i.wrapping_mul(0x9e3779b97f4a7c15)
            )
            .unwrap();
        }
        writeln!(file, "last record").unwrap();
        drop(file);
        let entry = export.stage(&path, "obsycfw-1.log".into()).unwrap();
        fs::write(&path, "private").unwrap();
        let mut bytes = Cursor::new(Vec::new());
        let mut zip = BudgetedZip::new(&mut bytes);
        assert!(matches!(zip.add_log_or_tail(&entry, 450000), LogFit::Tail));
        zip.finish("manifest").unwrap();
        let mut archive = zip::ZipArchive::new(bytes).unwrap();
        let mut tail = String::new();
        archive
            .by_index(0)
            .unwrap()
            .read_to_string(&mut tail)
            .unwrap();
        assert!(tail.ends_with("last record\n") && tail.contains("[UID]"));
        assert!(!tail.contains("123456789") && !tail.contains("private"));
    }
}
