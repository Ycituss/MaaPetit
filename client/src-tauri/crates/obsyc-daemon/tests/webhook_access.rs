use obsyc_config::{AppConfigState, WebhookSpec};
use serde_json::json;
use std::{
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn local_operator_must_supply_exact_saved_fields_and_can_revoke() {
    // The daemon process must have access to the same directory as the test runner.
    let root = tempfile::tempdir().unwrap();
    let open = || AppConfigState::acquire(root.path(), root.path()).unwrap();
    let input = json!({"id":"receiver", "url":"http://127.0.0.1:3210/sensitive",
        "headers":"X-Key: sensitive", "body":"{}"});
    let spec: WebhookSpec = serde_json::from_value(input.clone()).unwrap();
    let mut channel = input.clone();
    channel["type"] = json!("customWebhook");
    open()
        .commit(
            0,
            json!({"version":"1.0","instances":[],
                "settings":{"externalNotification":{"configs":[channel]}}
            }),
        )
        .unwrap();

    let run = |action: &str, data: &serde_json::Value| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_obsycd"))
            .arg("--base-dir")
            .arg(root.path())
            .args(["--private-webhook", action])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(data.to_string().as_bytes())
            .unwrap();
        let result = child.wait_with_output().unwrap();
        for bytes in [&result.stdout, &result.stderr] {
            assert!(!String::from_utf8_lossy(bytes).contains("sensitive"));
        }
        if !result.status.success() {
            eprintln!(
                "{} {}",
                result.status,
                String::from_utf8_lossy(&result.stderr)
            );
        }
        result.status.success()
    };
    let mut edited = input.clone();
    edited["body"] = json!("[]");
    assert!(!run("allow", &edited));
    assert!(!open().private_webhook_access(&spec, None).unwrap());
    assert!(run("allow", &input));
    assert!(open().private_webhook_access(&spec, None).unwrap());
    assert!(!run("revoke", &edited));
    assert!(open().private_webhook_access(&spec, None).unwrap());
    assert!(run("revoke", &input));
    assert!(!open().private_webhook_access(&spec, None).unwrap());
}
