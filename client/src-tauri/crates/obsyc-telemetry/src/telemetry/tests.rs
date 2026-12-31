use super::*;
use sentry::protocol::{EnvelopeItem, ItemContainer, Log, LogLevel};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

struct InMemoryTransport {
    envelopes: Arc<Mutex<Vec<sentry::Envelope>>>,
}

impl sentry::Transport for InMemoryTransport {
    fn send_envelope(&self, envelope: sentry::Envelope) {
        self.envelopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(envelope);
    }
}

static SENTRY_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(target_os = "linux")]
#[test]
fn startup_survives_missing_ca_certificates() {
    // Keep the empty trust store and process-wide Sentry state out of other tests.
    const CHILD: &str = "OBSYC_TEST_NO_CA";
    const DONE: &str = "startup completed without telemetry";
    if std::env::var_os(CHILD).is_none() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("interface.json"),
            r#"{"name":"offline","version":"1.0.0","telemetry":{"sentry":{"dsn":"https://public@127.0.0.1:9/1"}}}"#,
        )
        .unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "telemetry::tests::startup_survives_missing_ca_certificates",
                "--nocapture",
            ])
            .env_clear()
            .env(CHILD, "1")
            .env("MXU_TELEMETRY_FORCE", "1")
            .env("SSL_CERT_FILE", "/dev/null")
            .env("SSL_CERT_DIR", dir.path())
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stdout).contains(DONE));
        return;
    }

    let root = std::env::current_dir().unwrap();
    let state = AppConfigState::open(&root, &root);
    init_at_startup(&state);
    assert!(desired_telemetry_config().is_some());
    assert!(!is_active());
    on_app_exit();
    println!("{DONE}");
}

struct IntegrityTagGuard;

impl Drop for IntegrityTagGuard {
    fn drop(&mut self) {
        *INTEGRITY_TAGS.lock().unwrap_or_else(|e| e.into_inner()) = None;
        sentry::Hub::run(sentry::Hub::main(), || {
            sentry::configure_scope(|scope| {
                scope.remove_tag("integrity.status");
                scope.remove_tag("integrity.reason");
            });
        });
        sentry::Hub::main().bind_client(None);
    }
}

#[test]
fn integrity_tags_attach_to_sentry_events_logs_and_worker_transactions_offline() {
    let _serial = SENTRY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = IntegrityTagGuard;
    let envelopes = Arc::new(Mutex::new(Vec::new()));
    let transport: Arc<dyn sentry::Transport> = Arc::new(InMemoryTransport {
        envelopes: Arc::clone(&envelopes),
    });

    let mut options = sentry::ClientOptions::new()
        .dsn("https://public@example.invalid/1")
        .traces_sample_rate(1.0)
        .enable_logs(true)
        .before_send(attach_integrity_tags_to_event)
        .before_send_log(logs::preserve_trace);
    options.transport = Some(Arc::new(move |_: &sentry::ClientOptions| Arc::clone(&transport)));

    let client = Arc::new(sentry::Client::from_config(options));
    sentry::Hub::main().bind_client(Some(Arc::clone(&client)));

    // Spawn a worker thread that touches Hub::current() BEFORE integrity tags are set,
    // reproducing Tauri/Tokio/ObsycFW worker thread-local Hub cloning.
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (go_tx, go_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let _ = sentry::Hub::current();
        ready_tx.send(()).expect("notify main");
        go_rx.recv().expect("wait for tags");

        // 1. Event on worker thread
        sentry::capture_message("worker diagnostic event", sentry::Level::Warning);

        // 2. Log on worker thread
        sentry::Hub::current().capture_log(Log {
            level: LogLevel::Warn,
            body: "worker diagnostic log".into(),
            trace_id: None,
            timestamp: std::time::SystemTime::now(),
            severity_number: None,
            attributes: BTreeMap::new(),
        });

        // 3. Transaction finished on worker thread via the same scope pattern as finish_run
        let tx = sentry::start_transaction(sentry::TransactionContext::new("task.run", "obsyc.run"));
        sentry::with_scope(
            |scope| {
                if let Some((status, reason)) = current_integrity_tags() {
                    scope.set_tag("integrity.status", status);
                    scope.set_tag("integrity.reason", reason);
                }
            },
            || tx.finish(),
        );
    });

    ready_rx.recv().expect("worker initialized");
    set_integrity_tags("official_modified", "files_tampered");
    go_tx.send(()).expect("resume worker");
    worker.join().expect("worker finished");

    // Flush batched logs and events into the in-memory transport (no network call).
    client.flush(Some(std::time::Duration::from_secs(2)));

    let captured = envelopes.lock().unwrap_or_else(|e| e.into_inner());
    let mut saw_event = false;
    let mut saw_log = false;
    let mut saw_tx = false;

    for envelope in captured.iter() {
        for item in envelope.items() {
            match item {
                EnvelopeItem::Event(ev) => {
                    assert_eq!(
                        ev.tags.get("integrity.status").map(String::as_str),
                        Some("official_modified")
                    );
                    assert_eq!(
                        ev.tags.get("integrity.reason").map(String::as_str),
                        Some("files_tampered")
                    );
                    saw_event = true;
                }
                EnvelopeItem::Transaction(tx) => {
                    assert_eq!(
                        tx.tags.get("integrity.status").map(String::as_str),
                        Some("official_modified")
                    );
                    assert_eq!(
                        tx.tags.get("integrity.reason").map(String::as_str),
                        Some("files_tampered")
                    );
                    saw_tx = true;
                }
                EnvelopeItem::ItemContainer(ItemContainer::Logs(batch)) => {
                    for log in batch {
                        assert_eq!(
                            log.attributes
                                .get("integrity.status")
                                .and_then(|v| v.0.as_str()),
                            Some("official_modified")
                        );
                        assert_eq!(
                            log.attributes
                                .get("integrity.reason")
                                .and_then(|v| v.0.as_str()),
                            Some("files_tampered")
                        );
                        saw_log = true;
                    }
                }
                _ => {}
            }
        }
    }

    assert!(saw_event, "expected Sentry Event envelope");
    assert!(saw_log, "expected Sentry Log envelope");
    assert!(saw_tx, "expected Sentry Transaction envelope");
    drop(captured);

    // Updating tags overwrites stale values (e.g. after user fixes files and rechecks).
    set_integrity_tags("official_clean", "ok");
    let updated = attach_integrity_tags_to_event(sentry::protocol::Event::new())
        .expect("event should not be dropped");
    assert_eq!(
        updated.tags.get("integrity.status").map(String::as_str),
        Some("official_clean")
    );
    assert_eq!(
        updated.tags.get("integrity.reason").map(String::as_str),
        Some("ok")
    );
}

struct RunTelemetryTestGuard;

impl Drop for RunTelemetryTestGuard {
    fn drop(&mut self) {
        if let Ok(mut runs) = RUNS.lock() {
            runs.clear();
        }
        sentry::Hub::run(sentry::Hub::main(), || {
            let guard = TELEMETRY_GUARD
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            drop(guard);
            sentry::Hub::main().bind_client(None);
        });
        DIAGNOSTICS_ENABLED.store(true, Ordering::SeqCst);
        ROUTE_TELEMETRY_ENABLED.store(true, Ordering::SeqCst);
    }
}

#[test]
fn on_run_failed_forces_failure_status_and_clears_pending_metas() {
    let _serial = SENTRY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _cleanup = RunTelemetryTestGuard;
    DIAGNOSTICS_ENABLED.store(true, Ordering::SeqCst);
    ROUTE_TELEMETRY_ENABLED.store(false, Ordering::SeqCst);

    let envelopes = Arc::new(Mutex::new(Vec::new()));
    let transport: Arc<dyn sentry::Transport> = Arc::new(InMemoryTransport {
        envelopes: Arc::clone(&envelopes),
    });

    let mut options = sentry::ClientOptions::new()
        .dsn("https://public@example.invalid/1")
        .traces_sample_rate(1.0);
    options.transport = Some(Arc::new(move |_: &sentry::ClientOptions| {
        Arc::clone(&transport)
    }));

    sentry::Hub::run(sentry::Hub::main(), || {
        let guard = sentry::init(options);
        *TELEMETRY_GUARD.lock().unwrap_or_else(|e| e.into_inner()) = Some(guard);

        // Case 1: Segment 0 succeeded completely (has_failed == false, metas empty),
        // then a later segment failed before submission. Must still report failure, not success.
        on_run_start("inst-seg0-ok", &["close_game".into(), "start_game".into()], None);
        if let Some(mut posting) = begin_posting("inst-seg0-ok") {
            posting.register(
                101,
                TaskMeta {
                    name: "close_game".into(),
                    options: BTreeMap::new(),
                },
            );
        }
        on_task_start("inst-seg0-ok", 101);
        on_task_finished("inst-seg0-ok", 101, true);
        on_run_failed("inst-seg0-ok");
        assert!(
            !RUNS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key("inst-seg0-ok"),
            "RUNS must not retain finished transaction"
        );

        // Case 2: Segment 0 aborted early leaving uncompleted tasks in run.metas.
        // on_run_failed must force-close and release the RUNS entry instead of returning early.
        on_run_start("inst-aborted", &["claim_mail".into(), "close_game".into()], None);
        if let Some(mut posting) = begin_posting("inst-aborted") {
            posting.register(
                201,
                TaskMeta {
                    name: "claim_mail".into(),
                    options: BTreeMap::new(),
                },
            );
            posting.register(
                202,
                TaskMeta {
                    name: "close_game".into(),
                    options: BTreeMap::new(),
                },
            );
        }
        on_task_start("inst-aborted", 201);
        on_run_failed("inst-aborted");
        assert!(
            !RUNS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key("inst-aborted"),
            "RUNS must not leak transaction when metas is still non-empty"
        );

        // Case 3: Partial post_task failure marks the run failed so even when every
        // successfully queued task succeeds, natural completion still reports failure.
        on_run_start(
            "inst-partial-post",
            &["start_game".into(), "claim_mail".into()],
            None,
        );
        if let Some(mut posting) = begin_posting("inst-partial-post") {
            posting.mark_failed();
            posting.register(
                301,
                TaskMeta {
                    name: "claim_mail".into(),
                    options: BTreeMap::new(),
                },
            );
        }
        on_task_start("inst-partial-post", 301);
        on_task_finished("inst-partial-post", 301, true);
        on_run_finished("inst-partial-post");
        assert!(
            !RUNS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key("inst-partial-post"),
            "RUNS must not retain transaction after natural finish"
        );

        let guard = TELEMETRY_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(guard);
    });

    let expected_status = serde_json::to_value(SpanStatus::InternalError).unwrap();
    let captured = envelopes.lock().unwrap_or_else(|e| e.into_inner());
    let mut tx_count = 0usize;
    for envelope in captured.iter() {
        for item in envelope.items() {
            if let EnvelopeItem::Transaction(tx) = item {
                let value = serde_json::to_value(tx).expect("serialize transaction");
                assert_eq!(value["contexts"]["trace"]["status"], expected_status);
                let result = value["contexts"]["trace"]["data"]["result"]
                    .as_str()
                    .or_else(|| value["extra"]["result"].as_str());
                assert_eq!(result, Some("failure"));
                tx_count += 1;
            }
        }
    }
    assert_eq!(tx_count, 3, "expected three failed transactions");
}

#[test]
fn an_event_says_how_many_screenshots_were_left_out() {
    let FailureAttachmentOutcome::Omitted { status, detail, .. } =
        attachment_error_outcome(ImageBundleError::NotMaskable { skipped: 2 })
    else {
        panic!("nothing may be attached");
    };
    assert_eq!(status, "not_maskable");
    assert!(detail.contains("(2 left out)"), "{detail}");
}
