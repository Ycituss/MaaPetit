//! Only the host resolves management handles. No credential is accepted as a handle.
use obsyc_aggregator::{
    publication_window,
    AggregatorEndpoint::{self, *},
    AggregatorError,
};
use obsyc_config::PublicationFile;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

mod agent;
mod requests;
pub use agent::run_agent_store;
pub use requests::{fetch, mutate};

const CHANNELS: [AggregatorEndpoint; 5] = [
    ShopItems,
    VegetablePrices,
    FeaturedFlowers,
    ConsignmentItems,
    WantedItems,
];
const UNAVAILABLE: &str = "Publication credentials unavailable";
const ACCEPTED: &str =
    "Publication accepted but credentials could not be saved. Check your posts before retrying.";

type Tokens = BTreeMap<String, String>;
#[derive(Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Group {
    window_key: String,
    tokens: Tokens,
}

#[derive(Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Snapshot {
    #[serde(
        default,
        deserialize_with = "present_client",
        skip_serializing_if = "Option::is_none"
    )]
    client_token: Option<String>,
    #[serde(default)]
    owners: BTreeMap<String, Group>,
}

#[derive(Default, Deserialize, Serialize)]
struct Records {
    secrets: Snapshot,
    handles: Tokens,
    removed: BTreeSet<String>,
}

fn present_client<'de, D: serde::Deserializer<'de>>(input: D) -> Result<Option<String>, D::Error> {
    String::deserialize(input).map(Some)
}

fn random_id() -> String {
    format!("{:032x}", rand::random::<u128>())
}

fn error(message: &str) -> AggregatorError {
    AggregatorError {
        code: if message == ACCEPTED {
            "PUBLICATION_ACCEPTED"
        } else {
            "PUBLICATION_STORE"
        }
        .into(),
        message: message.into(),
        retry_after_ms: 0,
        status: 409,
    }
}

fn valid_token(token: &str) -> bool {
    !token.trim().is_empty() && token.len() <= 512
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

impl Records {
    fn active(&mut self, endpoint: AggregatorEndpoint) -> &mut Group {
        let window_key = publication_window(endpoint);
        let group = self
            .secrets
            .owners
            .entry(endpoint.name().into())
            .or_default();
        if group.window_key != window_key {
            self.removed
                .retain(|key| !key.starts_with(&format!("{}/", endpoint.name())));
            *group = Group {
                window_key,
                ..Group::default()
            };
        }
        group
    }

    fn import(&mut self, legacy: Snapshot) -> Result<(), AggregatorError> {
        if let Some(token) = legacy.client_token {
            if !valid_token(&token)
                || self
                    .secrets
                    .client_token
                    .as_ref()
                    .is_some_and(|v| v != &token)
            {
                return Err(error(UNAVAILABLE));
            }
            self.secrets.client_token = Some(token);
        }
        self.secrets.client_token.get_or_insert_with(random_id);
        for (channel, group) in legacy.owners {
            let endpoint = CHANNELS
                .into_iter()
                .find(|v| v.name() == channel)
                .ok_or_else(|| error(UNAVAILABLE))?;
            let current = publication_window(endpoint);
            if !obsyc_aggregator::valid_publication_window(endpoint, &group.window_key)
                || group.window_key > current
                || group
                    .tokens
                    .iter()
                    .any(|(id, t)| !valid_id(id) || !valid_token(t))
            {
                return Err(error(UNAVAILABLE));
            }
            if group.window_key < current {
                continue;
            }
            for (id, token) in group.tokens {
                if self.removed.contains(&format!("{channel}/{id}")) {
                    continue;
                }
                let existing = self
                    .active(endpoint)
                    .tokens
                    .entry(id)
                    .or_insert_with(|| token.clone());
                if *existing != token {
                    return Err(error(UNAVAILABLE));
                }
            }
        }
        Ok(())
    }

    fn snapshot(&mut self) -> Snapshot {
        let mut result = Snapshot::default();
        let mut handles = Tokens::new();
        let mut handle = |token: &String| {
            let id = self
                .handles
                .entry(token.clone())
                .or_insert_with(random_id)
                .clone();
            handles.insert(token.clone(), id.clone());
            id
        };
        result.client_token = self.secrets.client_token.as_ref().map(&mut handle);
        for (channel, group) in &self.secrets.owners {
            result.owners.insert(
                channel.clone(),
                Group {
                    window_key: group.window_key.clone(),
                    tokens: group
                        .tokens
                        .iter()
                        .map(|(id, t)| (id.clone(), handle(t)))
                        .collect(),
                },
            );
        }
        self.handles = handles;
        result
    }
}

fn transaction_in<T>(
    root: &std::path::Path,
    source: &str,
    change: impl FnOnce(&mut Records) -> Result<T, AggregatorError>,
) -> Result<T, AggregatorError> {
    let file = PublicationFile::lock(root, source).map_err(|_| error(UNAVAILABLE))?;
    let original = file.read().map_err(|_| error(UNAVAILABLE))?;
    let mut records: Records = match original.as_deref() {
        Some(data) => serde_json::from_str(data).map_err(|_| error(UNAVAILABLE))?,
        None => Records::default(),
    };
    for endpoint in CHANNELS {
        records.active(endpoint);
    }
    let result = change(&mut records)?;
    let data = serde_json::to_string(&records).map_err(|_| error(UNAVAILABLE))?;
    if Some(data.as_str()) != original.as_deref() {
        file.save(&data).map_err(|_| error(UNAVAILABLE))?;
    }
    Ok(result)
}

fn transaction<T>(
    source: &str,
    change: impl FnOnce(&mut Records) -> Result<T, AggregatorError>,
) -> Result<T, AggregatorError> {
    let root = obsyc_storage::get_app_data_dir().map_err(|_| error(UNAVAILABLE))?;
    transaction_in(&root, source, change)
}

#[cfg(test)]
fn prepare_in(
    root: &std::path::Path,
    source: &str,
    legacy: Snapshot,
) -> Result<Snapshot, AggregatorError> {
    transaction_in(root, source, |records| {
        records.import(legacy)?;
        Ok(records.snapshot())
    })
}

pub fn prepare(source: &str, legacy: Snapshot) -> Result<Snapshot, AggregatorError> {
    transaction(source, |records| {
        records.import(legacy)?;
        Ok(records.snapshot())
    })
}
