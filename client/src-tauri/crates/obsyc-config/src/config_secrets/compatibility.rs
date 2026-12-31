use super::*;

mod multi_account_tests {
    use super::*;
    use crate::keychain::CredentialStore;
    use std::collections::HashMap;
    use std::sync::Mutex;

    #[derive(Default)]
    struct MemStore {
        entries: Mutex<HashMap<String, String>>,
        fail_msg: Option<String>,
    }

    impl MemStore {
        fn failing(msg: &str) -> Self {
            Self {
                entries: Mutex::new(HashMap::new()),
                fail_msg: Some(msg.to_string()),
            }
        }
    }

    impl CredentialStore for MemStore {
        fn get(&self, account: &str) -> Result<Option<String>, String> {
            if let Some(msg) = &self.fail_msg {
                return Err(msg.clone());
            }
            Ok(self.entries.lock().unwrap().get(account).cloned())
        }

        fn set(&self, account: &str, secret: &str) -> Result<(), String> {
            if let Some(msg) = &self.fail_msg {
                return Err(msg.clone());
            }
            self.entries
                .lock()
                .unwrap()
                .insert(account.to_string(), secret.to_string());
            Ok(())
        }

        fn delete(&self, account: &str) -> Result<(), String> {
            if let Some(msg) = &self.fail_msg {
                return Err(msg.clone());
            }
            self.entries.lock().unwrap().remove(account);
            Ok(())
        }

        fn list_accounts(&self) -> Result<Vec<String>, String> {
            if let Some(msg) = &self.fail_msg {
                return Err(msg.clone());
            }
            Ok(self.entries.lock().unwrap().keys().cloned().collect())
        }
    }

    #[test]
    fn proxy_migration_and_locked_roundtrip() {
        let owner = MemStore::default();
        let other = MemStore::default();
        let url = "http://user:dummy@localhost:8080";
        let mut saved = serde_json::json!({"settings":{"proxy":{"url":url}}});
        transform_with_store(&owner, "demo", &mut saved, MigrateStored).unwrap();
        assert!(!saved.to_string().contains("dummy"));
        let locked = open_lenient_with_store(&other, "demo", saved.clone());
        assert_eq!(locked.config["settings"]["proxy"]["url"], "");
        assert_eq!(locked.locked_secrets.len(), 1);
        let result = seal_preserving_locked_with_store(
            &other, "demo", &saved, locked.config, Seal, true,
        ).unwrap();
        assert_eq!(result.config, saved);
        let mut changed = saved.clone();
        changed["settings"]["proxy"]["url"] = serde_json::json!("http://another:80");
        assert!(seal_preserving_locked_with_store(
            &other, "demo", &saved, changed.clone(), Seal, false,
        ).is_err());
        let replaced = seal_preserving_locked_with_store(
            &owner, "demo", &saved, changed.clone(), Seal, true,
        ).unwrap();
        assert_eq!(replaced.config, changed);
        let mut reset = saved.clone();
        reset_locked_with_store(&other, "demo", &mut reset);
        assert!(reset["settings"].get("proxy").is_none());
        let opened = open_lenient_with_store(&owner, "demo", result.config);
        assert_eq!(opened.config["settings"]["proxy"]["url"], url);
        let mut plain = serde_json::json!({"settings":{"proxy":{"url":"http://localhost:8080"}}});
        let original = plain.clone();
        transform_with_store(&MemStore::failing("offline"), "demo", &mut plain, Seal).unwrap();
        assert_eq!(plain, original);
    }

    fn sample_rich_config() -> Value {
        serde_json::json!({
            "version": "1.0",
            "settings": {
                "theme": "light",
                "externalNotification": {
                    "delivery": { "enable": true },
                    "configs": [
                        {
                            "id": "ch-1",
                            "type": "customWebhook",
                            "enabled": true,
                            "url": "https://hook.example/secret-1",
                            "headers": "Authorization: Bearer tok-1",
                            "body": "{\"msg\":\"hi\"}"
                        },
                        {
                            "type": "customWebhook",
                            "enabled": true,
                            "url": "https://hook.example/legacy-no-id"
                        }
                    ]
                }
            },
            "globalOptionValues": {
                "GlobalAuth": {
                    "values": {},
                    "encryptedValues": { "apiKey": "global-secret-123" }
                }
            },
            "instances": [
                {
                    "id": "inst-1",
                    "name": "Main",
                    "preAction": {
                        "program": "legacy.exe",
                        "args": "--legacy-token=abc"
                    },
                    "preActions": [
                        { "id": "pa-1", "program": "a.exe", "args": "--pwd=111" },
                        { "program": "b.exe", "args": "--pwd=222" }
                    ],
                    "tasks": [
                        {
                            "id": "t-hook",
                            "taskName": "__MXU_WEBHOOK__",
                            "optionValues": {
                                "__MXU_WEBHOOK_OPTION__": {
                                    "values": { "url": "https://task.example/wh" }
                                }
                            }
                        },
                        {
                            "id": "t-launch",
                            "taskName": "__MXU_LAUNCH__",
                            "optionValues": {
                                "__MXU_LAUNCH_OPTION__": {
                                    "values": { "program": "game.exe", "args": "--auth=xyz" }
                                },
                                "__MXU_LAUNCH_CMD_OPTION__": { "value": false }
                            }
                        },
                        {
                            "id": "t-pw",
                            "taskName": "DailyTask",
                            "optionValues": {
                                "LoginOpt": {
                                    "values": {},
                                    "encryptedValues": { "pass": "hunter2" }
                                }
                            }
                        }
                    ]
                }
            ],
            "recentlyClosed": [
                {
                    "id": "inst-closed",
                    "name": "Closed",
                    "preActions": [
                        { "id": "pa-closed", "program": "c.exe", "args": "--closed-secret" }
                    ],
                    "tasks": []
                }
            ]
        })
    }

    #[test]
    fn multi_account_degraded_open_save_preserves_ciphertexts_for_original_account() {
        let store_a = MemStore::default();
        let store_b = MemStore::default();
        let mut stored = sample_rich_config();
        transform_with_store(&store_a, "Obsyc", &mut stored, Operation::Seal).unwrap();

        // Account B opens leniently: locked fields are blanked, ordinary settings remain intact
        let opened_b = open_lenient_with_store(&store_b, "Obsyc", stored.clone());
        assert_eq!(opened_b.config["settings"]["theme"], "light");
        assert!(!opened_b.locked_secrets.is_empty());
        assert!(opened_b
            .locked_secrets
            .iter()
            .all(|e| e.reason == SecretErrorKind::KeyMissing));
        // Locked notification url blanked, legacy no-id channel keeps no id
        assert_eq!(
            opened_b.config["settings"]["externalNotification"]["configs"][0]["url"],
            ""
        );
        assert!(
            opened_b.config["settings"]["externalNotification"]["configs"][1]
                .get("id")
                .is_none()
        );
        assert_eq!(opened_b.config["instances"][0]["preAction"]["args"], "");
        assert_eq!(opened_b.config["instances"][0]["preActions"][0]["args"], "");
        assert_eq!(opened_b.config["instances"][0]["preActions"][1]["args"], "");
        assert_eq!(
            opened_b.config["instances"][0]["tasks"][0]["optionValues"]["__MXU_WEBHOOK_OPTION__"]
                ["values"]["url"],
            ""
        );
        assert!(
            opened_b.config["instances"][0]["tasks"][2]["optionValues"]["LoginOpt"]
                .get("encryptedValues")
                .is_none()
        );
        assert!(opened_b.config["globalOptionValues"]["GlobalAuth"]
            .get("encryptedValues")
            .is_none());
        assert_eq!(
            opened_b.config["recentlyClosed"][0]["preActions"][0]["args"],
            ""
        );

        // Account B edits a non-secret setting and saves -> original ciphertexts preserved bit-for-bit
        let mut edited_b = opened_b.config.clone();
        edited_b["settings"]["theme"] = serde_json::json!("dark");
        let SealPreservingOutcome {
            config: saved_b,
            status: status_b,
            ..
        } = seal_preserving_locked_with_store(
            &store_b,
            "Obsyc",
            &stored,
            edited_b,
            Operation::Seal,
            true,
        )
        .unwrap();
        assert_eq!(saved_b["settings"]["theme"], "dark");
        assert_eq!(status_b.locked_secrets.len(), opened_b.locked_secrets.len());
        assert_eq!(
            saved_b["settings"]["externalNotification"]["configs"][0]["url"],
            stored["settings"]["externalNotification"]["configs"][0]["url"]
        );
        assert_eq!(
            saved_b["settings"]["externalNotification"]["configs"][1]["url"],
            stored["settings"]["externalNotification"]["configs"][1]["url"]
        );
        assert_eq!(
            saved_b["instances"][0]["preAction"]["args"],
            stored["instances"][0]["preAction"]["args"]
        );
        assert_eq!(
            saved_b["recentlyClosed"][0]["preActions"][0]["args"],
            stored["recentlyClosed"][0]["preActions"][0]["args"]
        );

        // Account A re-opens and recovers every original plaintext
        let opened_a = open_lenient_with_store(&store_a, "Obsyc", saved_b);
        assert!(opened_a.locked_secrets.is_empty());
        assert_eq!(opened_a.config["settings"]["theme"], "dark");
        assert_eq!(
            opened_a.config["settings"]["externalNotification"]["configs"][0]["url"],
            "https://hook.example/secret-1"
        );
        assert_eq!(
            opened_a.config["settings"]["externalNotification"]["configs"][1]["url"],
            "https://hook.example/legacy-no-id"
        );
        assert_eq!(
            opened_a.config["instances"][0]["preAction"]["args"],
            "--legacy-token=abc"
        );
        assert_eq!(
            opened_a.config["instances"][0]["preActions"][1]["args"],
            "--pwd=222"
        );
        assert_eq!(
            opened_a.config["instances"][0]["tasks"][2]["optionValues"]["LoginOpt"]["values"]
                ["pass"],
            "hunter2"
        );
        assert_eq!(
            opened_a.config["globalOptionValues"]["GlobalAuth"]["values"]["apiKey"],
            "global-secret-123"
        );
    }

    #[test]
    fn single_kek_guard_rejects_mixed_key_writes_and_webui_locked_deletes() {
        let store_a = MemStore::default();
        let store_b = MemStore::default();
        let mut stored = sample_rich_config();
        transform_with_store(&store_a, "Obsyc", &mut stored, Operation::Seal).unwrap();

        let opened_b = open_lenient_with_store(&store_b, "Obsyc", stored.clone());

        // Attempt 1: overwrite a locked field -> MixedKeyRejected
        let mut overwrite_locked = opened_b.config.clone();
        overwrite_locked["instances"][0]["preActions"][0]["args"] = serde_json::json!("--new");
        let err = seal_preserving_locked_with_store(
            &store_b,
            "Obsyc",
            &stored,
            overwrite_locked,
            Operation::Seal,
            true,
        )
        .unwrap_err();
        assert_eq!(err.kind, SecretErrorKind::MixedKeyRejected);

        // Attempt 2: add a brand-new secret while locked v2 exists -> MixedKeyRejected
        let mut add_new_secret = opened_b.config.clone();
        add_new_secret["settings"]["externalNotification"]["configs"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "ch-new",
                "type": "customWebhook",
                "enabled": true,
                "url": "https://new.example/hook"
            }));
        let err2 = seal_preserving_locked_with_store(
            &store_b,
            "Obsyc",
            &stored,
            add_new_secret,
            Operation::Seal,
            true,
        )
        .unwrap_err();
        assert_eq!(err2.kind, SecretErrorKind::MixedKeyRejected);

        // Attempt 3: WebUI (allow_delete_locked = false) tries to delete a locked instance -> LockedDeleteForbidden
        let mut web_delete = stored.clone();
        web_delete["recentlyClosed"] = serde_json::json!([]);
        let err3 = seal_preserving_locked_with_store(
            &store_b,
            "Obsyc",
            &stored,
            web_delete,
            Operation::Seal,
            false,
        )
        .unwrap_err();
        assert_eq!(err3.kind, SecretErrorKind::LockedDeleteForbidden);
    }

    #[test]
    fn migrate_stored_allows_cdk_metadata_update_while_preserving_locked_v2() {
        let store_a = MemStore::default();
        let store_b = MemStore::default();
        let mut stored = sample_rich_config();
        transform_with_store(&store_a, "Obsyc", &mut stored, Operation::Seal).unwrap();

        let mut incoming = stored.clone();
        incoming["settings"]["mirrorChyan"] = serde_json::json!({
            "cdkConfigured": true,
            "cdkLast4": "9999"
        });
        let SealPreservingOutcome {
            config: saved,
            status,
            ..
        } = seal_preserving_locked_with_store(
            &store_b,
            "Obsyc",
            &stored,
            incoming,
            Operation::MigrateStored,
            true,
        )
        .unwrap();
        assert_eq!(saved["settings"]["mirrorChyan"]["cdkLast4"], "9999");
        assert!(!status.locked_secrets.is_empty());
    }

    #[test]
    fn store_unavailable_records_store_error_without_blocking_open() {
        let store_a = MemStore::default();
        let broken_store = MemStore::failing("DBus Secret Service locked");
        let mut stored = sample_rich_config();
        transform_with_store(&store_a, "Obsyc", &mut stored, Operation::Seal).unwrap();

        let opened = open_lenient_with_store(&broken_store, "Obsyc", stored);
        assert!(!opened.locked_secrets.is_empty());
        assert_eq!(
            opened.store_error.as_deref(),
            Some("DBus Secret Service locked")
        );
        assert!(opened
            .locked_secrets
            .iter()
            .all(|e| e.reason == SecretErrorKind::StoreUnavailable));
    }

    #[test]
    fn reset_locked_clears_v2_disables_cleared_channel_and_allows_new_kek() {
        let store_a = MemStore::default();
        let store_b = MemStore::default();
        let mut stored = sample_rich_config();
        transform_with_store(&store_a, "Obsyc", &mut stored, Operation::Seal).unwrap();

        let opened = reset_locked_with_store(&store_b, "Obsyc", &mut stored);
        assert!(opened.locked_secrets.is_empty());
        assert_eq!(
            stored["settings"]["externalNotification"]["configs"][0]["enabled"],
            false
        );
        assert_eq!(
            stored["settings"]["externalNotification"]["configs"][0]["url"],
            ""
        );

        // Account B can now seal new secrets with its own KEK
        let mut fresh = opened.config;
        fresh["instances"][0]["preActions"][0]["args"] = serde_json::json!("--b-secret");
        let SealPreservingOutcome {
            config: sealed_b,
            status,
            ..
        } = seal_preserving_locked_with_store(
            &store_b,
            "Obsyc",
            &stored,
            fresh,
            Operation::Seal,
            true,
        )
        .unwrap();
        assert!(status.locked_secrets.is_empty());
        assert!(sealed_b["instances"][0]["preActions"][0]["args"]
            .as_str()
            .unwrap()
            .starts_with(PREFIX));
    }

    #[test]
    fn coexisting_plaintext_secret_is_preserved_but_not_reported_locked() {
        let store_a = MemStore::default();
        let store_b = MemStore::default();
        let mut stored = sample_rich_config();
        transform_with_store(&store_a, "Obsyc", &mut stored, Operation::Seal).unwrap();
        stored["instances"][0]["preActions"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "pa-plain",
                "program": "c.exe",
                "args": "--plain-arg"
            }));

        let opened = open_lenient_with_store(&store_b, "Obsyc", stored.clone());
        assert!(
            opened.locked_secrets.iter().all(|entry| !matches!(
                &entry.scope,
                LockedSecretScope::PreAction { action_key, .. } if action_key == "pa-plain"
            )),
            "plaintext coexisting value must not be reported as locked: {:?}",
            opened.locked_secrets
        );
        assert_eq!(
            opened.config["instances"][0]["preActions"][2]["args"],
            "--plain-arg"
        );

        let mut incoming = opened.config.clone();
        incoming["settings"]["theme"] = serde_json::json!("dark");
        let outcome = seal_preserving_locked_with_store(
            &store_b,
            "Obsyc",
            &stored,
            incoming,
            Operation::Seal,
            true,
        )
        .expect("plaintext coexisting secret must not trigger mixedKeyRejected");
        assert_eq!(
            outcome.config["instances"][0]["preActions"][2]["args"],
            "--plain-arg"
        );

        let mut reopened = outcome.config;
        transform_with_store(&store_a, "Obsyc", &mut reopened, Operation::Open).unwrap();
        assert!(
            reopened["settings"]["externalNotification"]["configs"][0]["url"]
                .as_str()
                .unwrap()
                .starts_with("https://")
        );
    }

    #[test]
    fn telegram_protects_all_fields_and_never_falls_back_to_the_whole_chat_on_reset() {
        let owner = MemStore::default();
        let other = MemStore::default();
        let project = "telegram-locked";
        let channel = serde_json::json!({"id":"tg", "type":"telegram", "enabled":true,
            "botToken":"123456:synthetic-telegram-sentinel", "chatId":"-987654321", "messageThreadId":"19"});
        let mut stored = serde_json::json!({"settings":{"externalNotification":{"configs":[channel]}}});
        transform_with_store(&owner, project, &mut stored, Operation::Seal).unwrap();
        let saved = &stored["settings"]["externalNotification"]["configs"][0];
        for field in ["botToken", "chatId", "messageThreadId"] {
            assert!(saved[field].as_str().unwrap().starts_with("enc:v2:"));
        }
        let locked = open_lenient_with_store(&other, project, stored.clone());
        assert_eq!(locked.locked_secrets.len(), 3);
        let opened = open_lenient_with_store(&owner, project, stored.clone());
        assert_eq!(opened.config["settings"]["externalNotification"]["configs"][0], channel);
        stored["settings"]["externalNotification"]["configs"][0]["messageThreadId"] =
            serde_json::json!("enc:v2:broken");
        let reset = reset_locked_with_store(&owner, project, &mut stored);
        let target = &reset.config["settings"]["externalNotification"]["configs"][0];
        assert_eq!(target["enabled"], false);
        assert_eq!(target["messageThreadId"], "");
    }

    #[test]
    fn bark_device_key_is_locked_and_reset_disables_the_channel() {
        let owner = MemStore::default();
        let other = MemStore::default();
        let project = "bark-locked";
        let channel = serde_json::json!({"id":"bk", "type":"bark", "enabled":true,
            "deviceKey":"SyntheticBarkDeviceKey22", "group":"Obsyc", "level":"timeSensitive"});
        let mut stored = serde_json::json!({"settings":{"externalNotification":{"configs":[channel]}}});
        transform_with_store(&owner, project, &mut stored, Operation::Seal).unwrap();
        let saved = &stored["settings"]["externalNotification"]["configs"][0];
        assert!(saved["deviceKey"].as_str().unwrap().starts_with("enc:v2:"));
        let locked = open_lenient_with_store(&other, project, stored.clone());
        assert_eq!(locked.locked_secrets.len(), 1);
        let opened = open_lenient_with_store(&owner, project, stored.clone());
        assert_eq!(opened.config["settings"]["externalNotification"]["configs"][0], channel);
        let reset = reset_locked_with_store(&other, project, &mut stored);
        let target = &reset.config["settings"]["externalNotification"]["configs"][0];
        assert_eq!(target["enabled"], false);
        assert_eq!(target["deviceKey"], "");
    }

    #[test]
    fn serverchan_max_send_key_is_locked_and_reset_disables_the_channel() {
        let store_a = MemStore::default();
        let store_b = MemStore::default();
        let project = "serverchan-max-locked";
        let key = "scx-310529-Ab3Ab3Ab3Ab3Ab3Ab3Ab3Ab3";
        let mut stored = serde_json::json!({
            "settings": {
                "externalNotification": {
                    "delivery": { "enable": true },
                    "configs": [{
                        "id": "scm",
                        "type": "serverChanMax",
                        "enabled": true,
                        "sendKey": key
                    }]
                }
            }
        });
        transform_with_store(&store_a, project, &mut stored, Operation::Seal).unwrap();
        let sealed = stored["settings"]["externalNotification"]["configs"][0]["sendKey"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(sealed.starts_with("enc:v2:"));
        assert!(!sealed.contains(key));

        let opened_b = open_lenient_with_store(&store_b, project, stored.clone());
        let blanked = &opened_b.config["settings"]["externalNotification"]["configs"][0];
        assert_eq!(blanked["sendKey"], "");
        assert!(opened_b
            .locked_secrets
            .iter()
            .any(|entry| entry.field == "sendKey"));

        let mut reset = stored.clone();
        let after_reset = reset_locked_with_store(&store_b, project, &mut reset);
        assert_eq!(
            after_reset.config["settings"]["externalNotification"]["configs"][0]["sendKey"],
            ""
        );
        assert_eq!(
            after_reset.config["settings"]["externalNotification"]["configs"][0]["enabled"],
            false
        );

        let opened_a = open_lenient_with_store(&store_a, project, stored);
        assert_eq!(
            opened_a.config["settings"]["externalNotification"]["configs"][0]["sendKey"],
            key
        );
    }

    #[test]
    fn reject_sealed_payload_blocks_only_leading_ciphertext() {
        assert!(reject_sealed_payload("enc:v2:abc").is_err());
        assert!(reject_sealed_payload("{\"url\":\"enc:v2:abc\"}").is_err());
        assert!(reject_sealed_payload("--note=enc:v2:abc").is_ok());
        assert!(reject_sealed_payload("{\"url\":\"https://example/enc:v2:abc\"}").is_ok());
    }

    #[test]
    fn reserved_explicit_id_does_not_claim_locked_legacy_slot() {
        let store = MemStore::default();
        let mut stored = serde_json::json!({"settings":{"externalNotification":{"configs":[
            {"id":"","type":"customWebhook","url":"https://first.example"},
            {"id":"__legacy_channel_idx_0__","type":"customWebhook","url":"https://second.example"}
        ]}}});
        transform_with_store(&store, "Obsyc", &mut stored, Operation::Seal).unwrap();
        let incoming = serde_json::json!({"settings":{"externalNotification":{"configs":[
            {"id":"__legacy_channel_idx_0__","type":"customWebhook","url":""},
            {"id":"","legacyChannelIndex":0,"type":"customWebhook","url":""}
        ]}}});
        let outcome = seal_preserving_locked_with_store(
            &MemStore::default(),
            "Obsyc",
            &stored,
            incoming,
            Operation::Seal,
            false,
        )
        .unwrap();
        let saved = &outcome.config["settings"]["externalNotification"]["configs"];
        let original = &stored["settings"]["externalNotification"]["configs"];
        assert_eq!(saved[0], original[1]);
        assert_eq!(saved[1], original[0]);
    }

    #[test]
    fn hidden_future_channel_preserves_locked_legacy_slot() {
        let owner = MemStore::default();
        let other = MemStore::default();
        let mut stored = serde_json::json!({"version":"1.0","settings":{"externalNotification":{
            "configs":[{"type":"future","url":"enc:v2:opaque"},
                       {"id":"","type":"customWebhook","url":"https://example.invalid"}]
        }}});
        transform_with_store(&owner, "Obsyc", &mut stored, Operation::Seal).unwrap();
        let mut previous = stored.clone();
        let mut slot = 1;
        for _ in 0..2 {
            let mut edit = serde_json::json!({"version":"1.0","settings":{"externalNotification":{
                "configs":[{"id":"","legacyChannelIndex":slot,"type":"customWebhook","url":""}]
            }}});
            crate::future_channels::preserve(&previous, &mut edit).unwrap();
            let result = seal_preserving_locked_with_store(
                &other, "Obsyc", &previous, edit, Operation::Seal, true,
            ).unwrap();
            assert_eq!(result.config, stored);
            assert_eq!(result.status.locked_secrets.len(), 1);
            assert!(!result.deleted_locked_secrets);
            slot = crate::future_channels::visible_slots(&result.config).unwrap()[0];
            previous = result.config;
        }
    }

    #[test]
    fn synthetic_legacy_channel_id_preserves_ciphertext_after_deleting_preceding_channel() {
        let store_a = MemStore::default();
        let store_b = MemStore::default();
        let mut stored = serde_json::json!({
            "version": "1.0",
            "settings": {
                "externalNotification": {
                    "delivery": { "enable": true },
                    "configs": [
                        { "id": "", "type": "customWebhook", "name": "LegacyA", "url": "https://a.example/hook" },
                        { "id": "", "type": "customWebhook", "name": "LegacyB", "url": "https://b.example/hook" }
                    ]
                }
            },
            "instances": []
        });
        transform_with_store(&store_a, "Obsyc", &mut stored, Operation::Seal).unwrap();

        // Account B opens in degraded mode; frontend assigns synthetic IDs `__legacy_channel_idx_0__`
        // and `__legacy_channel_idx_1__`, then user deletes LegacyA (index 0).
        let mut incoming = serde_json::json!({
            "version": "1.0",
            "settings": {
                "externalNotification": {
                    "delivery": { "enable": true },
                    "configs": [
                        { "id": "__legacy_channel_idx_1__", "type": "customWebhook", "name": "LegacyB", "url": "" }
                    ]
                }
            },
            "instances": []
        });

        let outcome = seal_preserving_locked_with_store(
            &store_b,
            "Obsyc",
            &stored,
            incoming.take(),
            Operation::Seal,
            true,
        )
        .expect("deleting LegacyA must preserve LegacyB via synthetic key");
        assert!(outcome.deleted_locked_secrets);
        assert_eq!(outcome.status.locked_secrets.len(), 1);
        assert_eq!(
            outcome.config["settings"]["externalNotification"]["configs"][0]["id"],
            ""
        );

        // Switching back to Account A must decrypt LegacyB's exact URL (not LegacyA's!)
        let mut reopened_a = outcome.config;
        transform_with_store(&store_a, "Obsyc", &mut reopened_a, Operation::Open).unwrap();
        assert_eq!(
            reopened_a["settings"]["externalNotification"]["configs"][0]["url"],
            "https://b.example/hook"
        );
    }

    #[test]
    fn stale_degraded_view_blocks_overwrite_after_store_recovery_and_coexisting_legacy() {
        let store_a = MemStore::default();
        let mut stored = serde_json::json!({
            "version": "1.0",
            "instances": [{
                "id": "inst-1",
                "preActions": [{ "id": "pa-1", "program": "a.exe", "args": "--secret" }],
                "tasks": []
            }],
            "settings": { "theme": "light" }
        });
        transform_with_store(&store_a, "Obsyc", &mut stored, Operation::Seal).unwrap();

        // Client last loaded a sanitized degraded view (args: "") while store was unavailable,
        // then store_a recovered and baseline is now decryptable.
        let mut incoming = stored.clone();
        incoming["instances"][0]["preActions"][0]["args"] = serde_json::json!("");
        incoming["settings"]["theme"] = serde_json::json!("dark");

        let err = seal_preserving_locked_with_store_and_view(
            &store_a,
            "Obsyc",
            &stored,
            incoming,
            Operation::Seal,
            true,
            true,
        )
        .expect_err("must refuse overwriting recovered secrets from stale degraded view");
        assert_eq!(err.kind, SecretErrorKind::StaleDegradedView);

        // Coexisting legacy secret path: deleting last locked enc:v2: leaves a legacy plaintext
        // secret on disk; a subsequent stale degraded save with "" must also return StaleDegradedView.
        let store_b = MemStore::default();
        let mut mixed = stored.clone();
        mixed["instances"][0]["preActions"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "pa-legacy",
                "program": "b.exe",
                "args": "--legacy-secret"
            }));
        let mut save1_in = open_lenient_with_store(&store_b, "Obsyc", mixed.clone()).config;
        save1_in["instances"][0]["preActions"]
            .as_array_mut()
            .unwrap()
            .remove(0);
        let save1 = seal_preserving_locked_with_store_and_view(
            &store_b,
            "Obsyc",
            &mixed,
            save1_in.clone(),
            Operation::Seal,
            true,
            true,
        )
        .expect("deleting last locked v2 preserves coexisting legacy secret");
        assert!(save1.status.locked_secrets.is_empty());
        assert!(save1.had_legacy_coexisting);
        assert_eq!(
            save1.config["instances"][0]["preActions"][0]["args"],
            "--legacy-secret"
        );

        let err_legacy = seal_preserving_locked_with_store_and_view(
            &store_b,
            "Obsyc",
            &save1.config,
            save1_in,
            Operation::Seal,
            true,
            true,
        )
        .expect_err("stale degraded save must not wipe coexisting legacy secret");
        assert_eq!(err_legacy.kind, SecretErrorKind::StaleDegradedView);
    }

    #[test]
    fn seal_preserving_handles_non_object_encrypted_values_container_priority_and_omitted_option_keys(
    ) {
        let store_a = MemStore::default();
        let store_b = MemStore::default();
        let mut stored = serde_json::json!({
            "version": "1.0",
            "instances": [{
                "id": "shared-id",
                "tasks": [{
                    "id": "t-1",
                    "taskName": "Login",
                    "optionValues": {
                        "AuthOpt": {
                            "type": "input",
                            "values": { "pwd": "" },
                            "encryptedValues": { "pwd": "active-secret" }
                        }
                    }
                }]
            }],
            "recentlyClosed": [{
                "id": "shared-id",
                "tasks": [{
                    "id": "t-1",
                    "taskName": "Login",
                    "optionValues": {
                        "AuthOpt": {
                            "type": "input",
                            "values": { "pwd": "" },
                            "encryptedValues": { "pwd": "closed-secret" }
                        }
                    }
                }]
            }],
            "globalOptionValues": {
                "GlobalAuth": {
                    "type": "input",
                    "values": { "token": "" },
                    "encryptedValues": { "token": "global-secret" }
                }
            },
            "settings": { "theme": "light" }
        });
        transform_with_store(&store_a, "Obsyc", &mut stored, Operation::Seal).unwrap();

        // 1. Client omits AuthOpt and GlobalAuth after open masked them -> must restore both, not delete
        let incoming_omitted = serde_json::json!({
            "version": "1.0",
            "instances": [{
                "id": "shared-id",
                "tasks": [{ "id": "t-1", "taskName": "Login", "optionValues": {} }]
            }],
            "recentlyClosed": [{
                "id": "shared-id",
                "tasks": [{ "id": "t-1", "taskName": "Login", "optionValues": {} }]
            }],
            "globalOptionValues": {},
            "settings": { "theme": "dark" }
        });
        let outcome = seal_preserving_locked_with_store(
            &store_b,
            "Obsyc",
            &stored,
            incoming_omitted,
            Operation::Seal,
            false,
        )
        .expect("omitted optionValues/globalOptionValues keys must be restored");
        assert!(!outcome.deleted_locked_secrets);
        let mut reopened_a = outcome.config;
        transform_with_store(&store_a, "Obsyc", &mut reopened_a, Operation::Open).unwrap();
        assert_eq!(
            reopened_a["instances"][0]["tasks"][0]["optionValues"]["AuthOpt"]["values"]["pwd"],
            "active-secret"
        );
        assert_eq!(
            reopened_a["recentlyClosed"][0]["tasks"][0]["optionValues"]["AuthOpt"]["values"]["pwd"],
            "closed-secret"
        );
        assert_eq!(
            reopened_a["globalOptionValues"]["GlobalAuth"]["values"]["token"],
            "global-secret"
        );

        // 2. Non-object encryptedValues: null must NOT mark locked secret as preserved
        let incoming_null = serde_json::json!({
            "version": "1.0",
            "instances": [{
                "id": "shared-id",
                "tasks": [{
                    "id": "t-1",
                    "taskName": "Login",
                    "optionValues": {
                        "AuthOpt": { "type": "input", "values": { "pwd": "" }, "encryptedValues": null }
                    }
                }]
            }],
            "recentlyClosed": [{
                "id": "shared-id",
                "tasks": [{ "id": "t-1", "taskName": "Login", "optionValues": {} }]
            }],
            "globalOptionValues": {},
            "settings": { "theme": "dark" }
        });
        let err = seal_preserving_locked_with_store(
            &store_b,
            "Obsyc",
            &stored,
            incoming_null,
            Operation::Seal,
            false,
        )
        .expect_err("encryptedValues: null must trigger LockedDeleteForbidden in WebUI");
        assert_eq!(err.kind, SecretErrorKind::LockedDeleteForbidden);
    }

    #[test]
    fn coexisting_plaintext_secrets_do_not_trigger_mixed_key_rejected() {
        let store_a = MemStore::default();
        let store_b = MemStore::default();
        let mut stored = serde_json::json!({
            "version": "1.0",
            "instances": [{
                "id": "inst-1",
                "preActions": [{ "id": "pa-1", "program": "a.exe", "args": "--secret" }],
                "tasks": []
            }],
            "settings": { "theme": "light" }
        });
        transform_with_store(&store_a, "Obsyc", &mut stored, Operation::Seal).unwrap();
        // Inject a historical plaintext preAction alongside the locked enc:v2: preAction
        stored["instances"][0]["preActions"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "pa-legacy",
                "program": "b.exe",
                "args": "--historical-plaintext"
            }));

        let opened_b = open_lenient_with_store(&store_b, "Obsyc", stored.clone());
        let mut incoming = opened_b.config;
        incoming["settings"]["theme"] = serde_json::json!("dark");

        let outcome = seal_preserving_locked_with_store(
            &store_b,
            "Obsyc",
            &stored,
            incoming,
            Operation::Seal,
            true,
        )
        .expect("coexisting historical plaintext must not block ordinary settings save");
        assert!(outcome.had_legacy_coexisting);
        assert_eq!(
            outcome.config["instances"][0]["preActions"][1]["args"],
            "--historical-plaintext"
        );
    }

    #[test]
    fn corrupt_kek_in_store_reports_store_unavailable() {
        let store_a = MemStore::default();
        let mut stored = serde_json::json!({
            "version": "1.0",
            "instances": [{
                "id": "inst-1",
                "preActions": [{ "id": "pa-1", "program": "a.exe", "args": "--secret" }],
                "tasks": []
            }]
        });
        transform_with_store(&store_a, "Obsyc", &mut stored, Operation::Seal).unwrap();

        let corrupt_store = MemStore::default();
        let acct = format!(
            "config-v2:{}",
            crate::keychain::normalize_project("Obsyc")
        );
        corrupt_store.set(&acct, "not-valid-base64!!!").unwrap();
        let status = inspect_locked_with_store(&corrupt_store, "Obsyc", &stored);
        assert!(status.store_error.is_some());
        assert_eq!(
            status.locked_secrets[0].reason,
            SecretErrorKind::StoreUnavailable
        );
    }
}
