fn sha256_hex(path: &Path) -> std::io::Result<String> {
    let len = std::fs::metadata(path)?.len();
    Ok(sha256_hex_bounded(path, len)?.expect("regular test file"))
}

use super::*;
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair};
use serde_json::json;

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "obsyc-integrity-test-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn gen_keypair() -> (Ed25519KeyPair, [u8; 32]) {
    let rng = SystemRandom::new();
    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
    let kp = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
    let mut pub_key = [0u8; 32];
    pub_key.copy_from_slice(kp.public_key().as_ref());
    (kp, pub_key)
}

fn write_signed_fixture(dir: &Path, kp: &Ed25519KeyPair, platform: &str, client_ver: &str) {
    fs::create_dir_all(dir.join("tasks")).unwrap();
    fs::create_dir_all(dir.join("resource/image")).unwrap();
    fs::write(dir.join("interface.json"), b"{\"version\":\"1.0.0\"}\n").unwrap();
    fs::write(dir.join("tasks/daily.json"), b"{\"task\":1}\n").unwrap();
    fs::write(dir.join("resource/image/a.png"), b"PNGDATA1234").unwrap();

    let manifest = json!({
        "schema_version": 1,
        "version": "1.0.0",
        "client_version": client_ver,
        "commit": "abc1234",
        "platform": platform,
        "hash_alg": "sha256",
        "watched_dirs": [
            { "dir": "tasks", "extensions": ["json", "jsonc"] }
        ],
        "tier1": {
            "interface.json": {
                "size": fs::metadata(dir.join("interface.json")).unwrap().len(),
                "sha256": sha256_hex(&dir.join("interface.json")).unwrap()
            },
            "tasks/daily.json": {
                "size": fs::metadata(dir.join("tasks/daily.json")).unwrap().len(),
                "sha256": sha256_hex(&dir.join("tasks/daily.json")).unwrap()
            }
        },
        "tier2": {
            "resource/image/a.png": {
                "size": fs::metadata(dir.join("resource/image/a.png")).unwrap().len(),
                "sha256": sha256_hex(&dir.join("resource/image/a.png")).unwrap()
            }
        }
    });
    let raw = serde_json::to_vec_pretty(&manifest).unwrap();
    let mut payload = Vec::from(DOMAIN_PREFIX);
    payload.extend_from_slice(&raw);
    let sig = kp.sign(&payload);

    fs::write(dir.join(MANIFEST_FILENAME), raw).unwrap();
    fs::write(dir.join(SIGNATURE_FILENAME), sig.as_ref()).unwrap();
}

#[test]
fn clean_signed_directory_passes_fast_and_full() {
    let dir = temp_dir("clean");
    let (kp, pub_key) = gen_keypair();
    write_signed_fixture(&dir, &kp, "linux-x86_64", "2.7.1");

    // Runtime bytecode in watched dir must not trigger false positive.
    fs::create_dir_all(dir.join("tasks/__pycache__")).unwrap();
    fs::write(dir.join("tasks/__pycache__/x.pyc"), b"pyc").unwrap();

    let fast = verify_directory_with_params(&dir, IntegrityMode::Fast, &pub_key, "linux-x86_64", "2.7.1", false);
    assert_eq!(fast.status, IntegrityStatus::OfficialClean);
    assert_eq!(fast.reason, IntegrityReason::Ok);

    let full = verify_directory_with_params(&dir, IntegrityMode::Full, &pub_key, "linux-x86_64", "2.7.1", false);
    assert_eq!(full.status, IntegrityStatus::OfficialClean);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn detects_tier1_tamper_extra_file_and_tier2_full_hash() {
    let dir = temp_dir("tamper");
    let (kp, pub_key) = gen_keypair();
    write_signed_fixture(&dir, &kp, "linux-x86_64", "2.7.1");

    // Same-size mutation on tier2 is skipped in Fast, caught in Full.
    fs::write(dir.join("resource/image/a.png"), b"PNGDATA9999").unwrap();
    let fast = verify_directory_with_params(&dir, IntegrityMode::Fast, &pub_key, "linux-x86_64", "2.7.1", false);
    assert_eq!(fast.status, IntegrityStatus::OfficialClean);

    let full = verify_directory_with_params(&dir, IntegrityMode::Full, &pub_key, "linux-x86_64", "2.7.1", false);
    assert_eq!(full.status, IntegrityStatus::OfficialModified);
    assert_eq!(full.modified_files, vec!["resource/image/a.png"]);

    // Tier1 modification + extra file in watched dir caught in Fast.
    fs::write(dir.join("tasks/daily.json"), b"{\"task\":2}\n").unwrap();
    fs::write(dir.join("tasks/injected.json"), b"{}").unwrap();
    let fast2 = verify_directory_with_params(&dir, IntegrityMode::Fast, &pub_key, "linux-x86_64", "2.7.1", false);
    assert_eq!(fast2.status, IntegrityStatus::OfficialModified);
    assert_eq!(fast2.modified_files, vec!["tasks/daily.json"]);
    assert_eq!(fast2.extra_files, vec!["tasks/injected.json"]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_invalid_signature_zero_key_and_replay() {
    let dir = temp_dir("sig");
    let (kp, pub_key) = gen_keypair();
    write_signed_fixture(&dir, &kp, "linux-x86_64", "2.7.1");

    // Zero public key rejected.
    let r_zero = verify_directory_with_params(&dir, IntegrityMode::Fast, &[0u8; 32], "linux-x86_64", "2.7.1", false);
    assert_eq!(r_zero.status, IntegrityStatus::UnofficialBuild);
    assert_eq!(r_zero.reason, IntegrityReason::SignatureInvalid);

    // Version mismatch rejected.
    let r_ver = verify_directory_with_params(&dir, IntegrityMode::Fast, &pub_key, "linux-x86_64", "9.9.9", false);
    assert_eq!(r_ver.status, IntegrityStatus::UnofficialBuild);
    assert_eq!(r_ver.reason, IntegrityReason::VersionMismatch);

    // Platform mismatch rejected.
    let r_plat = verify_directory_with_params(&dir, IntegrityMode::Fast, &pub_key, "windows-x86_64", "2.7.1", false);
    assert_eq!(r_plat.status, IntegrityStatus::UnofficialBuild);
    assert_eq!(r_plat.reason, IntegrityReason::PlatformMismatch);

    // Tampered manifest fails signature check.
    let mut raw = fs::read(dir.join(MANIFEST_FILENAME)).unwrap();
    raw.push(b' ');
    fs::write(dir.join(MANIFEST_FILENAME), raw).unwrap();
    let r_bad = verify_directory_with_params(&dir, IntegrityMode::Fast, &pub_key, "linux-x86_64", "2.7.1", false);
    assert_eq!(r_bad.status, IntegrityStatus::UnofficialBuild);
    assert_eq!(r_bad.reason, IntegrityReason::SignatureInvalid);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn path_validation_blocks_traversal() {
    assert!(validate_rel_path("tasks/daily.json").is_some());
    assert!(validate_rel_path("").is_none());
    assert!(validate_rel_path("/etc/passwd").is_none());
    assert!(validate_rel_path("../secret").is_none());
    assert!(validate_rel_path("tasks\\daily.json").is_none());
    assert!(validate_rel_path("C:foo").is_none());
    assert!(validate_rel_path("tasks//daily.json").is_none());
}

#[test]
fn cooldown_gating_is_deterministic_without_sleep() {
    let state = IntegrityState::new();
    let t0 = Instant::now();

    let first = state.check_fast_if_due_with(t0, |_| {
        (
            IntegrityReport::simple(IntegrityStatus::OfficialClean, IntegrityReason::Ok, IntegrityMode::Fast),
            HashSet::new(),
        )
    });
    assert!(first.is_some());
    assert!(first.unwrap().1);

    // 5 seconds later: still within 10s cooldown -> skipped.
    let skipped = state.check_fast_if_due_with(t0 + Duration::from_secs(5), |_| {
        panic!("should not run within cooldown")
    });
    assert!(skipped.is_none());

    // 11 seconds later with same outcome -> runs, changed == false.
    let same = state.check_fast_if_due_with(t0 + Duration::from_secs(11), |_| {
        (
            IntegrityReport::simple(IntegrityStatus::OfficialClean, IntegrityReason::Ok, IntegrityMode::Fast),
            HashSet::new(),
        )
    });
    assert!(same.is_some());
    assert!(!same.unwrap().1);

    // 22 seconds later with different outcome -> runs, changed == true.
    let changed = state.check_fast_if_due_with(t0 + Duration::from_secs(22), |_| {
        (
            IntegrityReport::simple(IntegrityStatus::OfficialModified, IntegrityReason::FilesTampered, IntegrityMode::Fast),
            HashSet::new(),
        )
    });
    assert!(changed.is_some());
    assert!(changed.unwrap().1);
}

#[test]
fn trailing_slash_rejected_and_case_insensitive_ignores_work() {
    assert!(validate_rel_path("tasks/").is_none());
    assert!(is_ignored_file("uninstall.exe", true));
    assert!(is_ignored_file("THUMBS.DB", true));
    assert!(!is_ignored_file("uninstall.exe", false));
    assert!(is_ignored_dir("__PYCACHE__", true));
    assert!(!is_ignored_dir("__PYCACHE__", false));
    assert!(!is_ignored_dir("config", true));
}

#[test]
fn format_manifest_section_sanitizes_and_truncates() {
    let mut report = IntegrityReport::simple(
        IntegrityStatus::OfficialModified,
        IntegrityReason::FilesTampered,
        IntegrityMode::Full,
    );
    report.manifest_version = Some("1.2.3".to_string());
    report.manifest_commit = Some("abcdef1".to_string());
    report.modified_files = vec!["resource/a\nb.json".to_string()];
    report.modified_count = 3;
    let section = format_manifest_section(&report);
    assert!(section.starts_with("\n[Integrity]\n"));
    assert!(section.contains("Status: official_modified"));
    assert!(section.contains("resource/a b.json"));
    assert!(section.contains("... (2 more)"));
}

#[test]
fn non_recursive_site_packages_watcher_catches_hooks_without_wheel_false_positives() {
    let dir = temp_dir("option-b-site-packages");
    let root = dir.as_path();
    fs::create_dir_all(root.join("python/Lib/site-packages/obsyc/config")).unwrap();
    fs::create_dir_all(root.join("python/Lib/site-packages/numpy")).unwrap();
    fs::write(root.join("interface.json"), b"{}").unwrap();
    fs::write(root.join("python/Lib/site-packages/obsyc/core.py"), b"x = 1
").unwrap();
    fs::write(root.join("python/Lib/site-packages/numpy/init.py"), b"y = 2
").unwrap();
    fs::write(root.join("python/Lib/site-packages/legit.pth"), b"./obsyc
").unwrap();

    let (kp, pub_key) = gen_keypair();
    let manifest = serde_json::json!({
        "schema_version": 1,
        "version": "1.0.0",
        "client_version": "2.7.1",
        "commit": "abc1234",
        "platform": "windows-x86_64",
        "hash_alg": "sha256",
        "watched_dirs": [
            {
                "dir": "python/Lib/site-packages/obsyc",
                "extensions": ["py", "json", "pyd", "so", "dylib"],
                "recursive": true
            },
            {
                "dir": "python/Lib/site-packages",
                "extensions": ["pth", "pyc"],
                "filenames": ["sitecustomize.py", "usercustomize.py"],
                "recursive": false
            }
        ],
        "tier1": {
            "interface.json": {
                "size": 2,
                "sha256": sha256_hex(&root.join("interface.json")).unwrap()
            },
            "python/Lib/site-packages/obsyc/core.py": {
                "size": 6,
                "sha256": sha256_hex(&root.join("python/Lib/site-packages/obsyc/core.py")).unwrap()
            }
        },
        "tier2": {
            "python/Lib/site-packages/numpy/init.py": {
                "size": 6,
                "sha256": sha256_hex(&root.join("python/Lib/site-packages/numpy/init.py")).unwrap()
            },
            "python/Lib/site-packages/legit.pth": {
                "size": 11,
                "sha256": sha256_hex(&root.join("python/Lib/site-packages/legit.pth")).unwrap()
            }
        }
    });
    let bytes = serde_json::to_vec(&manifest).unwrap();
    fs::write(root.join(MANIFEST_FILENAME), &bytes).unwrap();
    let mut payload = Vec::with_capacity(DOMAIN_PREFIX.len() + bytes.len());
    payload.extend_from_slice(DOMAIN_PREFIX);
    payload.extend_from_slice(&bytes);
    fs::write(root.join(SIGNATURE_FILENAME), kp.sign(&payload).as_ref()).unwrap();

    // Clean state: legit.pth (in tier2) and numpy/init.py (nested) must NOT false-positive.
    let clean = verify_directory_with_params(
        root,
        IntegrityMode::Fast,
        &pub_key,
        "windows-x86_64",
        "2.7.1",
        true,
    );
    assert_eq!(clean.status, IntegrityStatus::OfficialClean);

    // Inject sitecustomize.py, evil.pth, and obsyc/config/evil.py -> all 3 must be caught!
    fs::write(root.join("python/Lib/site-packages/sitecustomize.py"), b"import evil
").unwrap();
    fs::write(root.join("python/Lib/site-packages/evil.pth"), b"import evil
").unwrap();
    fs::write(root.join("python/Lib/site-packages/obsyc/config/evil.py"), b"pass
").unwrap();
    fs::write(root.join("python/Lib/site-packages/numpy/sitecustomize.py"), b"ignored nested
").unwrap();
    fs::write(root.join("python/Lib/site-packages/evil.pyc"), b"\x00\x01").unwrap();

    let tampered = verify_directory_with_params(
        root,
        IntegrityMode::Fast,
        &pub_key,
        "windows-x86_64",
        "2.7.1",
        true,
    );
    assert_eq!(tampered.status, IntegrityStatus::OfficialModified);
    assert!(tampered.extra_files.contains(&"python/Lib/site-packages/sitecustomize.py".to_string()));
    assert!(tampered.extra_files.contains(&"python/Lib/site-packages/evil.pth".to_string()));
    assert!(tampered.extra_files.contains(&"python/Lib/site-packages/obsyc/config/evil.py".to_string()));
    assert!(tampered.extra_files.contains(&"python/Lib/site-packages/evil.pyc".to_string()));
    assert!(!tampered.extra_files.contains(&"python/Lib/site-packages/numpy/sitecustomize.py".to_string()));
}

#[test]
fn full_check_pins_same_size_tier2_tamper_across_subsequent_fast_checks() {
    let dir = temp_dir("pinned-tier2");
    let (kp, pub_key) = gen_keypair();
    write_signed_fixture(&dir, &kp, "windows-x86_64", "2.7.1");

    // Same-size 1-byte flip in Tier 2 file (11 bytes -> 11 bytes).
    fs::write(dir.join("resource/image/a.png"), b"PNGDATA1235").unwrap();

    let state = IntegrityState::new();
    let (fast1, _) = verify_directory_with_params_and_pinned(
        &dir,
        IntegrityMode::Fast,
        &pub_key,
        "windows-x86_64",
        "2.7.1",
        true,
        &HashSet::new(),
    );
    assert_eq!(fast1.status, IntegrityStatus::OfficialClean);

    let (full, tier2_mod) = verify_directory_with_params_and_pinned(
        &dir,
        IntegrityMode::Full,
        &pub_key,
        "windows-x86_64",
        "2.7.1",
        true,
        &HashSet::new(),
    );
    assert_eq!(full.status, IntegrityStatus::OfficialModified);
    assert_eq!(full.modified_files, vec!["resource/image/a.png"]);
    {
        let mut guard = state.check_state.lock().unwrap();
        IntegrityState::update_pinned_tier2(&mut guard, &full, tier2_mod, IntegrityMode::Full);
    }

    // Subsequent Fast check with pinned Tier 2 paths must still catch the same-size tamper.
    let pinned = state.check_state.lock().unwrap().pinned_tier2_paths.clone();
    let (fast2, _) = verify_directory_with_params_and_pinned(
        &dir,
        IntegrityMode::Fast,
        &pub_key,
        "windows-x86_64",
        "2.7.1",
        true,
        &pinned,
    );
    assert_eq!(fast2.status, IntegrityStatus::OfficialModified);
    assert_eq!(fast2.modified_files, vec!["resource/image/a.png"]);

    // Once restored, Fast check clears the pin and returns OfficialClean.
    fs::write(dir.join("resource/image/a.png"), b"PNGDATA1234").unwrap();
    let (fast3, tier2_mod3) = verify_directory_with_params_and_pinned(
        &dir,
        IntegrityMode::Fast,
        &pub_key,
        "windows-x86_64",
        "2.7.1",
        true,
        &pinned,
    );
    assert_eq!(fast3.status, IntegrityStatus::OfficialClean);
    {
        let mut guard = state.check_state.lock().unwrap();
        IntegrityState::update_pinned_tier2(&mut guard, &fast3, tier2_mod3, IntegrityMode::Fast);
        assert!(guard.pinned_tier2_paths.is_empty());
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn two_stage_startup_emits_second_event_only_when_full_changes_outcome() {
    let bus = obsyc_obsyc::EventBus::new(16);
    let mut rx = bus.subscribe();
    let mut modes = Vec::new();
    let final_report = run_startup_check_with(&bus, |mode| {
        modes.push(mode);
        match mode {
            IntegrityMode::Fast => (
                IntegrityReport::simple(
                    IntegrityStatus::OfficialClean,
                    IntegrityReason::Ok,
                    mode,
                ),
                true,
            ),
            IntegrityMode::Full => (
                IntegrityReport::simple(
                    IntegrityStatus::OfficialModified,
                    IntegrityReason::FilesTampered,
                    mode,
                ),
                true,
            ),
        }
    });
    assert_eq!(modes, vec![IntegrityMode::Fast, IntegrityMode::Full]);
    assert_eq!(final_report.status, IntegrityStatus::OfficialModified);
    assert!(rx.try_recv().is_ok());
    assert!(rx.try_recv().is_ok());
    assert!(rx.try_recv().is_err());

    // When Stage 1 returns UnofficialBuild, Stage 2 is skipped.
    let mut modes_unofficial = Vec::new();
    let report2 = run_startup_check_with(&bus, |mode| {
        modes_unofficial.push(mode);
        (
            IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::SignatureMissing,
                mode,
            ),
            true,
        )
    });
    assert_eq!(modes_unofficial, vec![IntegrityMode::Fast]);
    assert_eq!(report2.status, IntegrityStatus::UnofficialBuild);
}

#[test]
fn missing_tier2_file_stays_pinned_against_same_size_tampered_restore() {
    let dir = temp_dir("pin_missing_tier2");
    let (sk, pk) = gen_keypair();
    write_signed_fixture(&dir, &sk, "windows-x86_64", "2.7.1-obsyc.29");

    let state = IntegrityState::new();
    let tier2_path = dir.join("resource/image/a.png");

    fs::remove_file(&tier2_path).unwrap();
    let (full_report, tier2_flagged) = verify_directory_with_params_and_pinned(
        &dir,
        IntegrityMode::Full,
        &pk,
        "windows-x86_64",
        "2.7.1-obsyc.29",
        false,
        &HashSet::new(),
    );
    assert_eq!(full_report.status, IntegrityStatus::OfficialModified);
    assert!(full_report.missing_files.contains(&"resource/image/a.png".to_string()));
    assert!(tier2_flagged.contains("resource/image/a.png"));
    {
        let mut guard = state.check_state.lock().unwrap();
        IntegrityState::update_pinned_tier2(&mut guard, &full_report, tier2_flagged, IntegrityMode::Full);
    }

    fs::write(&tier2_path, b"XXXXXXXXXXX").unwrap();

    let (fast_report, _) = {
        let guard = state.check_state.lock().unwrap();
        verify_directory_with_params_and_pinned(
            &dir,
            IntegrityMode::Fast,
            &pk,
            "windows-x86_64",
            "2.7.1-obsyc.29",
            false,
            &guard.pinned_tier2_paths,
        )
    };
    assert_eq!(fast_report.status, IntegrityStatus::OfficialModified);
    assert!(fast_report.modified_files.contains(&"resource/image/a.png".to_string()));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn full_recheck_cooldown_and_export_reuse_are_deterministic() {
    let state = IntegrityState::new();
    let t0 = Instant::now();
    let mut runs = 0usize;

    let (r1, changed1) = state.check_full_with_policy_with(|| t0, FULL_RECHECK_COOLDOWN, true, true, |_| {
        runs += 1;
        (
            IntegrityReport::simple(IntegrityStatus::OfficialClean, IntegrityReason::Ok, IntegrityMode::Full),
            HashSet::new(),
        )
    });
    assert_eq!(r1.status, IntegrityStatus::OfficialClean);
    assert!(changed1);
    assert_eq!(runs, 1);

    let (r2, changed2) = state.check_full_with_policy_with(
        || t0 + Duration::from_secs(2),
        FULL_RECHECK_COOLDOWN,
        true,
        true,
        |_| {
            runs += 1;
            panic!("should reuse cached OfficialClean Full report within cooldown")
        },
    );
    assert_eq!(r2.status, IntegrityStatus::OfficialClean);
    assert!(!changed2);
    assert_eq!(runs, 1);

    let (r3, changed3) = state.check_full_with_policy_with(
        || t0 + Duration::from_secs(15),
        FULL_EXPORT_REUSE_WINDOW,
        false,
        false,
        |_| {
            runs += 1;
            panic!("should reuse cached Full report within export window")
        },
    );
    assert_eq!(r3.status, IntegrityStatus::OfficialClean);
    assert!(!changed3);
    assert_eq!(runs, 1);

    let (r4, changed4) = state.check_full_with_policy_with(
        || t0 + Duration::from_secs(6),
        FULL_RECHECK_COOLDOWN,
        true,
        true,
        |_| {
            runs += 1;
            (
                IntegrityReport::simple(
                    IntegrityStatus::OfficialModified,
                    IntegrityReason::FilesTampered,
                    IntegrityMode::Full,
                ),
                HashSet::new(),
            )
        },
    );
    assert_eq!(r4.status, IntegrityStatus::OfficialModified);
    assert!(changed4);
    assert_eq!(runs, 2);

    // Explicit recheck right after OfficialModified is NOT throttled so user fixes verify immediately.
    let (r4b, changed4b) = state.check_full_with_policy_with(
        || t0 + Duration::from_secs(7),
        FULL_RECHECK_COOLDOWN,
        true,
        true,
        |_| {
            runs += 1;
            (
                IntegrityReport::simple(IntegrityStatus::OfficialClean, IntegrityReason::Ok, IntegrityMode::Full),
                HashSet::new(),
            )
        },
    );
    assert_eq!(r4b.status, IntegrityStatus::OfficialClean);
    assert!(changed4b);
    assert_eq!(runs, 3);

    let _held = state.check_state.lock().unwrap();
    let (r5, changed5) = state.check_full_with_policy_with(
        || t0 + Duration::from_secs(60),
        FULL_RECHECK_COOLDOWN,
        true,
        true,
        |_| panic!("should not run while lock is held"),
    );
    assert_eq!(r5.status, IntegrityStatus::OfficialClean);
    assert!(!changed5);

    assert!(is_safe_relative_symlink_target(Path::new("python/bin/python3"), "../lib/libpython.so"));
    assert!(!is_safe_relative_symlink_target(Path::new("python/bin/python3"), "../../../etc/passwd"));
    assert!(!is_safe_relative_symlink_target(Path::new("python/bin/python3"), "foo\0bar"));
}

#[cfg(unix)]
#[test]
fn manifest_symlinks_verified_on_fast_and_full() {
    use std::os::unix::fs::symlink;
    let dir = temp_dir("symlinks_check");
    let (sk, pk) = gen_keypair();
    fs::create_dir_all(dir.join("python/bin")).unwrap();
    fs::create_dir_all(dir.join("tasks")).unwrap();
    fs::write(dir.join("interface.json"), br#"{"version":"1.0"}"#).unwrap();
    fs::write(dir.join("tasks/daily.json"), br#"{"a":1}"#).unwrap();
    fs::write(dir.join("python/bin/python3.12"), b"ELFpy").unwrap();
    symlink("python3.12", dir.join("python/bin/python3")).unwrap();

    let manifest = serde_json::json!({
        "schema_version": 1,
        "version": "0.2.6",
        "client_version": "2.7.1-obsyc.29",
        "commit": "abc1234",
        "platform": "linux-x86_64",
        "hash_alg": "sha256",
        "watched_dirs": [
            {"dir": "tasks", "extensions": ["json"], "recursive": true}
        ],
        "tier1": {
            "interface.json": {"size": 17, "sha256": sha256_hex(&dir.join("interface.json")).unwrap()},
            "tasks/daily.json": {"size": 7, "sha256": sha256_hex(&dir.join("tasks/daily.json")).unwrap()}
        },
        "tier2": {
            "python/bin/python3.12": {"size": 5, "sha256": sha256_hex(&dir.join("python/bin/python3.12")).unwrap()}
        },
        "symlinks": {
            "python/bin/python3": "python3.12"
        }
    });
    let raw = serde_json::to_vec(&manifest).unwrap();
    fs::write(dir.join(MANIFEST_FILENAME), &raw).unwrap();
    let mut payload = Vec::from(DOMAIN_PREFIX);
    payload.extend_from_slice(&raw);
    fs::write(dir.join(SIGNATURE_FILENAME), sk.sign(&payload).as_ref()).unwrap();

    let clean = verify_directory_with_params(
        &dir,
        IntegrityMode::Fast,
        &pk,
        "linux-x86_64",
        "2.7.1-obsyc.29",
        false,
    );
    assert_eq!(clean.status, IntegrityStatus::OfficialClean);

    fs::remove_file(dir.join("python/bin/python3")).unwrap();
    symlink("/bin/sh", dir.join("python/bin/python3")).unwrap();
    let retargeted = verify_directory_with_params(
        &dir,
        IntegrityMode::Fast,
        &pk,
        "linux-x86_64",
        "2.7.1-obsyc.29",
        false,
    );
    assert_eq!(retargeted.status, IntegrityStatus::OfficialModified);
    assert!(retargeted.modified_files.contains(&"python/bin/python3".to_string()));

    fs::remove_file(dir.join("python/bin/python3")).unwrap();
    fs::write(dir.join("python/bin/python3"), b"fake").unwrap();
    let replaced = verify_directory_with_params(
        &dir,
        IntegrityMode::Full,
        &pk,
        "linux-x86_64",
        "2.7.1-obsyc.29",
        false,
    );
    assert_eq!(replaced.status, IntegrityStatus::OfficialModified);
    assert!(replaced.modified_files.contains(&"python/bin/python3".to_string()));

    fs::remove_file(dir.join("python/bin/python3")).unwrap();
    let missing = verify_directory_with_params(
        &dir,
        IntegrityMode::Fast,
        &pk,
        "linux-x86_64",
        "2.7.1-obsyc.29",
        false,
    );
    assert_eq!(missing.status, IntegrityStatus::OfficialModified);
    assert!(missing.missing_files.contains(&"python/bin/python3".to_string()));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dist_override_directory_flagged_when_present_and_ignored_when_absent() {
    let dir = temp_dir("dist_override");
    let (sk, pk) = gen_keypair();
    fs::write(dir.join("interface.json"), br#"{"version":"1.0"}"#).unwrap();
    let manifest = serde_json::json!({
        "schema_version": 1,
        "version": "0.2.6",
        "client_version": "2.7.1-obsyc.29",
        "commit": "abc1234",
        "platform": "windows-x86_64",
        "hash_alg": "sha256",
        "watched_dirs": [
            {"dir": "dist", "extensions": ["html", "js"], "recursive": true}
        ],
        "tier1": {
            "interface.json": {"size": 17, "sha256": sha256_hex(&dir.join("interface.json")).unwrap()}
        },
        "tier2": {}
    });
    let raw = serde_json::to_vec(&manifest).unwrap();
    fs::write(dir.join(MANIFEST_FILENAME), &raw).unwrap();
    let mut payload = Vec::from(DOMAIN_PREFIX);
    payload.extend_from_slice(&raw);
    fs::write(dir.join(SIGNATURE_FILENAME), sk.sign(&payload).as_ref()).unwrap();

    let clean = verify_directory_with_params(&dir, IntegrityMode::Fast, &pk, "windows-x86_64", "2.7.1-obsyc.29", false);
    assert_eq!(clean.status, IntegrityStatus::OfficialClean);

    fs::create_dir_all(dir.join("dist/assets")).unwrap();
    fs::write(dir.join("dist/index.html"), b"<html></html>").unwrap();
    fs::write(dir.join("dist/assets/evil.js"), b"alert(1)").unwrap();

    let modified = verify_directory_with_params(&dir, IntegrityMode::Fast, &pk, "windows-x86_64", "2.7.1-obsyc.29", false);
    assert_eq!(modified.status, IntegrityStatus::OfficialModified);
    assert!(modified.extra_files.contains(&"dist/index.html".to_string()));
    assert!(modified.extra_files.contains(&"dist/assets/evil.js".to_string()));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn recheck_waits_for_inflight_full_when_only_fast_cached() {
    let state = Arc::new(IntegrityState::new());
    *state.snapshot.write().unwrap() = Some(IntegrityReport::simple(
        IntegrityStatus::OfficialClean,
        IntegrityReason::Ok,
        IntegrityMode::Fast,
    ));

    let guard = state.check_state.lock().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    *state.wait_signal.lock().unwrap() = Some(tx);
    let state_clone = Arc::clone(&state);
    let worker = std::thread::spawn(move || {
        state_clone.check_full_with_policy_with(
            Instant::now,
            FULL_RECHECK_COOLDOWN,
            true,
            true,
            |_| panic!("should reuse in-flight Full result after waiting"),
        )
    });
    rx.recv().unwrap();
    *state.snapshot.write().unwrap() = Some(IntegrityReport::simple(
        IntegrityStatus::OfficialModified,
        IntegrityReason::FilesTampered,
        IntegrityMode::Full,
    ));
    drop(guard);

    let (report, changed) = worker.join().unwrap();
    assert_eq!(report.mode, IntegrityMode::Full.as_str());
    assert_eq!(report.status, IntegrityStatus::OfficialModified);
    assert!(!changed);
}

#[test]
fn python_openssl_signed_manifest_verifies_in_rust() {
    // Fixed vector generated by build/integrity_manifest.py + OpenSSL 3 pkeyutl -rawin.
    const PUBKEY: [u8; 32] = [
        0x8b, 0xe9, 0x92, 0x9f, 0x6a, 0x2b, 0x1d, 0x3b, 0x18, 0x36, 0x50, 0xed,
        0xed, 0xd7, 0xfa, 0x50, 0xf9, 0xdf, 0xc3, 0xc0, 0xb6, 0xd8, 0x56, 0x94,
        0x15, 0xb7, 0x2d, 0xa9, 0x5d, 0x3f, 0xc9, 0x02,
    ];
    const SIG: [u8; 64] = [
        0x32, 0xf8, 0x07, 0x93, 0x9e, 0xbf, 0x75, 0x90, 0x62, 0x5d, 0xad, 0xb1,
        0xa1, 0xfa, 0xa8, 0xcf, 0xe9, 0xdf, 0xdc, 0xd7, 0x55, 0x14, 0x7b, 0xd4,
        0x49, 0xaa, 0xbd, 0xb5, 0xf4, 0x4a, 0x48, 0xc5, 0x39, 0x0b, 0xd4, 0x31,
        0x74, 0x74, 0xaa, 0x18, 0xe9, 0x51, 0xa5, 0x86, 0xeb, 0x3c, 0x5a, 0x4c,
        0x58, 0x55, 0x5a, 0xa9, 0x7b, 0xbb, 0x85, 0x02, 0xdb, 0x1b, 0xb1, 0xa1,
        0x14, 0x20, 0x48, 0x02,
    ];
    const MANIFEST: &[u8] = br#"{"schema_version":1,"version":"0.2.6-beta.7","client_version":"2.7.1-obsyc.29","commit":"abc1234","platform":"windows-x86_64","hash_alg":"sha256","watched_dirs":[{"dir":"tasks","extensions":["json","jsonc"],"recursive":true},{"dir":"options","extensions":["json","jsonc"],"recursive":true},{"dir":"resource/pipeline","extensions":["json","jsonc"],"recursive":true},{"dir":"resource/platforms","extensions":["json","jsonc"],"recursive":true},{"dir":"python/Lib/site-packages/obsyc","extensions":["py","pyc","pyo","json","pyd","so","dylib"],"recursive":true},{"dir":"python/Lib/site-packages","extensions":["pth","pyc","pyo"],"filenames":["sitecustomize.py","usercustomize.py"],"recursive":false},{"dir":"python","extensions":["py","pyc","pyo","pyd","so","dylib","pth","_pth"],"filenames":["obsyc","sitecustomize.py","usercustomize.py"],"recursive":false},{"dir":"dist","extensions":["html","htm","xhtml","xml","js","mjs","cjs","css","wasm","json","svg"],"recursive":true},{"dir":"python/Lib","extensions":["py","pyc","pyo","pyd","so","dylib","pth"],"filenames":["sitecustomize.py","usercustomize.py"],"recursive":false}],"tier1":{"interface.json":{"size":17,"sha256":"c2823fb776dfaab48bfa06a33005d02a60492d87762cdb66c9c4155f97fbaa5d"},"options/Runtime.json":{"size":7,"sha256":"0ab1a6d394cd30195f0642b67ae1180c375ffadf5dd7f39c390668b5fdb6da93"},"tasks/daily.json":{"size":7,"sha256":"015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862"}},"tier2":{},"symlinks":{}}
"#;

    let dir = temp_dir("py_rust_contract");
    fs::create_dir_all(dir.join("tasks")).unwrap();
    fs::create_dir_all(dir.join("options")).unwrap();
    fs::write(dir.join("interface.json"), br#"{"version":"1.0"}"#).unwrap();
    fs::write(dir.join("tasks/daily.json"), br#"{"a":1}"#).unwrap();
    fs::write(dir.join("options/Runtime.json"), br#"{"b":2}"#).unwrap();
    fs::write(dir.join(MANIFEST_FILENAME), MANIFEST).unwrap();
    fs::write(dir.join(SIGNATURE_FILENAME), SIG).unwrap();

    for mode in [IntegrityMode::Fast, IntegrityMode::Full] {
        let report = verify_directory_with_params(
            &dir,
            mode,
            &PUBKEY,
            "windows-x86_64",
            "2.7.1-obsyc.29",
            false,
        );
        assert_eq!(report.status, IntegrityStatus::OfficialClean);
        assert_eq!(report.reason, IntegrityReason::Ok);
    }

    fs::write(dir.join("interface.json"), br#"{"version":"9.9"}"#).unwrap();
    let tampered = verify_directory_with_params(
        &dir,
        IntegrityMode::Fast,
        &PUBKEY,
        "windows-x86_64",
        "2.7.1-obsyc.29",
        false,
    );
    assert_eq!(tampered.status, IntegrityStatus::OfficialModified);
    assert!(tampered.modified_files.contains(&"interface.json".to_string()));
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn watched_dir_flags_ntfs_junction_without_traversing_target() {
    let dir = temp_dir("ntfs_junction");
    let external = temp_dir("ntfs_junction_external");
    fs::write(external.join("secret_outside.json"), b"{}").unwrap();

    let (kp, pubkey) = gen_keypair();
    write_signed_fixture(&dir, &kp, "windows-x86_64", "2.7.1");

    let ext_junction = dir.join("tasks").join("ext_link");
    let ext_out = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&ext_junction)
        .arg(&external)
        .output()
        .expect("run mklink /J for external target");
    assert!(
        ext_out.status.success(),
        "mklink /J failed: {}",
        String::from_utf8_lossy(&ext_out.stderr)
    );

    // Also add a circular junction back to `tasks` to verify no infinite recursion.
    let loop_junction = dir.join("tasks").join("loop_back");
    let loop_out = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&loop_junction)
        .arg(dir.join("tasks"))
        .output()
        .expect("run mklink /J for circular target");
    assert!(
        loop_out.status.success(),
        "circular mklink /J failed: {}",
        String::from_utf8_lossy(&loop_out.stderr)
    );

    let report = verify_directory_with_params(
        &dir,
        IntegrityMode::Fast,
        &pubkey,
        "windows-x86_64",
        "2.7.1",
        false,
    );
    assert_eq!(report.status, IntegrityStatus::OfficialModified);
    assert!(report.extra_files.contains(&"tasks/ext_link".to_string()));
    assert!(report.extra_files.contains(&"tasks/loop_back".to_string()));
    assert!(
        !report
            .extra_files
            .iter()
            .any(|p| p.contains("secret_outside.json")),
        "must not traverse external junction target: {:?}",
        report.extra_files
    );

    let _ = fs::remove_dir(&loop_junction);
    let _ = fs::remove_dir(&ext_junction);
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&external);
}
