//! A short-lived host helper. Only the automatic publisher receives its client identifier.
use super::*;
use std::{
    fs,
    io::{Read, Write},
    path::Path,
};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Batch {
    window_key: String,
    #[serde(default)]
    client_token: Option<String>,
    #[serde(default)]
    tokens: Tokens,
}

fn update(root: &Path, batch: Batch) -> Result<String, String> {
    let file = PublicationFile::lock(root, "auto")?;
    let path = root.join("config/aggregator/publish_state.json");
    let current = file.read()?;
    let mut records: Records = match current.as_deref() {
        Some(data) => serde_json::from_str(data).map_err(|_| UNAVAILABLE)?,
        None => Records::default(),
    };
    let old = match fs::read_to_string(&path) {
        Ok(data) => Some(data),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(_) => return Err(UNAVAILABLE.into()),
    };
    if let Some(data) = &old {
        let legacy: Snapshot =
            serde_json::from_str(data.trim_start_matches('\u{feff}')).map_err(|_| UNAVAILABLE)?;
        if legacy.client_token.as_ref().is_some_and(|v| v.len() < 16)
            || legacy.owners.keys().any(|k| k != "shop_items")
        {
            return Err(UNAVAILABLE.into());
        }
        records.import(legacy).map_err(|_| UNAVAILABLE)?;
    }
    let client = records
        .secrets
        .client_token
        .get_or_insert_with(random_id)
        .clone();
    let group = records.active(ShopItems);
    if batch.window_key != group.window_key
        || (!batch.tokens.is_empty() && batch.client_token.as_ref() != Some(&client))
    {
        return Err(UNAVAILABLE.into());
    }
    for (id, token) in batch.tokens {
        if !valid_id(&id) || !valid_token(&token) {
            return Err(UNAVAILABLE.into());
        }
        group.tokens.insert(id, token);
    }
    let data = serde_json::to_string(&records).map_err(|_| UNAVAILABLE)?;
    if current.as_deref() != Some(data.as_str()) {
        file.save(&data)?;
    }
    if let Some(original) = old {
        if fs::read_to_string(&path).map_err(|_| UNAVAILABLE)? != original {
            return Err(UNAVAILABLE.into());
        }
        fs::remove_file(path).map_err(|_| UNAVAILABLE)?;
    }
    Ok(client)
}

fn serve() -> Result<(), String> {
    let root = std::env::var_os("OBSYC_DATA_DIR").ok_or(UNAVAILABLE)?;
    let batch = serde_json::from_reader(std::io::stdin().lock().take(256 * 1024))
        .map_err(|_| UNAVAILABLE)?;
    let client = update(Path::new(&root), batch)?;
    std::io::stdout()
        .write_all(client.as_bytes())
        .map_err(|_| UNAVAILABLE.into())
}

pub fn run_agent_store() {
    if std::env::args_os()
        .nth(1)
        .is_some_and(|v| v == "--aggregator-agent-store")
    {
        std::process::exit(if serve().is_ok() { 0 } else { 1 });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn read_records(root: &Path) -> Records {
        let file = PublicationFile::lock(root, "auto").unwrap();
        let data = file.read().unwrap().expect("expected persisted vault");
        serde_json::from_str(&data).unwrap()
    }

    #[test]
    fn migrates_bom_legacy_state_merges_batch_and_deletes_legacy_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let legacy_path = root.join("config/aggregator/publish_state.json");
        fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
        let window = publication_window(ShopItems);
        let legacy_client = "legacy-client-token-0123456789";
        let payload = format!(
            "\u{feff}{}",
            json!({
                "clientToken": legacy_client,
                "owners": {
                    "shop_items": {
                        "windowKey": window,
                        "tokens": { "post-1": "owner-legacy-1" }
                    }
                }
            })
        );
        fs::write(&legacy_path, payload).unwrap();

        let client = update(
            root,
            Batch {
                window_key: window,
                client_token: Some(legacy_client.into()),
                tokens: BTreeMap::from([("post-2".into(), "owner-batch-2".into())]),
            },
        )
        .unwrap();

        assert_eq!(client, legacy_client);
        assert!(!legacy_path.exists());
        let records = read_records(root);
        assert_eq!(records.secrets.client_token.as_deref(), Some(legacy_client));
        let tokens = &records.secrets.owners["shop_items"].tokens;
        assert_eq!(
            tokens.get("post-1").map(String::as_str),
            Some("owner-legacy-1")
        );
        assert_eq!(
            tokens.get("post-2").map(String::as_str),
            Some("owner-batch-2")
        );
    }

    #[test]
    fn preserves_corrupt_or_invalid_legacy_file_without_deleting() {
        let window = publication_window(ShopItems);
        let cases = [
            "{not valid json".to_owned(),
            json!({"clientToken": "too-short", "owners": {}}).to_string(),
            json!({
                "clientToken": "valid-client-token-0123456789",
                "owners": {
                    "wanted_items": { "windowKey": "", "tokens": { "p1": "owner-1" } }
                }
            })
            .to_string(),
        ];

        for original in cases {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            let legacy_path = root.join("config/aggregator/publish_state.json");
            fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
            fs::write(&legacy_path, &original).unwrap();

            assert!(update(
                root,
                Batch {
                    window_key: window.clone(),
                    client_token: None,
                    tokens: Tokens::new(),
                },
            )
            .is_err());
            assert!(legacy_path.exists());
            assert_eq!(fs::read_to_string(&legacy_path).unwrap(), original);
        }
    }

    #[test]
    fn preserves_conflicting_legacy_file_and_keeps_existing_vault() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let window = publication_window(ShopItems);
        let existing_client = update(
            root,
            Batch {
                window_key: window.clone(),
                client_token: None,
                tokens: Tokens::new(),
            },
        )
        .unwrap();
        assert_eq!(existing_client.len(), 32);

        let legacy_path = root.join("config/aggregator/publish_state.json");
        let conflict = json!({
            "clientToken": "conflicting-client-token-99999999",
            "owners": {
                "shop_items": {
                    "windowKey": window,
                    "tokens": { "post-1": "owner-conflict" }
                }
            }
        })
        .to_string();
        fs::write(&legacy_path, &conflict).unwrap();

        assert!(update(
            root,
            Batch {
                window_key: window,
                client_token: None,
                tokens: Tokens::new(),
            },
        )
        .is_err());
        assert!(legacy_path.exists());
        assert_eq!(fs::read_to_string(&legacy_path).unwrap(), conflict);
        assert_eq!(
            read_records(root).secrets.client_token.as_deref(),
            Some(existing_client.as_str())
        );
    }

    #[test]
    fn keeps_legacy_file_on_failed_batch_and_succeeds_on_retry() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let legacy_path = root.join("config/aggregator/publish_state.json");
        fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
        let window = publication_window(ShopItems);
        let legacy_client = "retry-client-token-0123456789";
        let payload = format!(
            "\u{feff}{}",
            json!({
                "clientToken": legacy_client,
                "owners": {
                    "shop_items": {
                        "windowKey": window,
                        "tokens": { "post-1": "owner-legacy-1" }
                    }
                }
            })
        );
        fs::write(&legacy_path, &payload).unwrap();

        assert!(update(
            root,
            Batch {
                window_key: "2000-01-01".into(),
                client_token: Some(legacy_client.into()),
                tokens: Tokens::new(),
            },
        )
        .is_err());
        assert!(legacy_path.exists());

        assert!(update(
            root,
            Batch {
                window_key: window.clone(),
                client_token: Some("wrong-client-token-0000000000".into()),
                tokens: BTreeMap::from([("post-2".into(), "owner-2".into())]),
            },
        )
        .is_err());
        assert!(legacy_path.exists());

        let client = update(
            root,
            Batch {
                window_key: window,
                client_token: Some(legacy_client.into()),
                tokens: BTreeMap::from([("post-2".into(), "owner-2".into())]),
            },
        )
        .unwrap();
        assert_eq!(client, legacy_client);
        assert!(!legacy_path.exists());
        let records = read_records(root);
        let tokens = &records.secrets.owners["shop_items"].tokens;
        assert_eq!(
            tokens.get("post-1").map(String::as_str),
            Some("owner-legacy-1")
        );
        assert_eq!(tokens.get("post-2").map(String::as_str), Some("owner-2"));
    }
}
