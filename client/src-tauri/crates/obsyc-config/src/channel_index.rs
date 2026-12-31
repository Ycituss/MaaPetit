use crate::channel_fields::SECRET_FIELDS;
use indexmap::IndexMap;
use serde_json::Value;
use std::sync::Arc;

/// Maximum number of persisted external notification channels aligned with
/// host delivery history retention (`delivery_history::MAX_CHANNELS_PER_REQUEST`).
pub const MAX_NOTIFICATION_CHANNELS: usize = 64;

/// A plan remembers only an identity and its generation, never a credential.
pub struct ChannelGrant {
    key: Arc<str>,
    revision: u64,
}

impl ChannelGrant {
    pub fn receipt_id(&self) -> String {
        if let Some(id) = self.key.strip_prefix("id:") {
            // Explicit IDs must not impersonate legacy slots or escaped IDs.
            if id.starts_with("__legacy_channel_idx_") || id.starts_with("__explicit__:") {
                format!("__explicit__:{id}")
            } else {
                id.to_owned()
            }
        } else {
            format!(
                "__legacy_channel_idx_{}__",
                self.key.trim_start_matches("legacy:")
            )
        }
    }
}

struct Slot {
    position: usize,
    revision: u64,
}

/// Positions refer to the immutable configs array in the same snapshot.
/// A tombstone rejects every occurrence of an ambiguous ID, including a third.
#[derive(Default)]
pub(crate) struct ChannelIndex {
    slots: IndexMap<Arc<str>, Option<Slot>>,
    first_qq: Option<usize>,
}

impl ChannelIndex {
    pub(crate) fn build(configs: &Value, revision: u64) -> Self {
        let mut index = Self::default();
        for (position, item) in configs.as_array().into_iter().flatten().enumerate() {
            if !item.is_object() {
                continue;
            }
            // Choose the command owner before validation. A broken first
            // account never delegates command access to a backup account.
            if index.first_qq.is_none() && item["type"] == "qqBot" && item["enabled"] != false {
                index.first_qq = Some(position);
            }
            let key = match item["id"].as_str().filter(|id| !id.is_empty()) {
                Some(id) => format!("id:{id}"),
                None => format!("legacy:{position}"),
            };
            index
                .slots
                .entry(key.into())
                .and_modify(|slot| *slot = None)
                .or_insert(Some(Slot { position, revision }));
        }
        index
    }

    fn slot(&self, key: &str) -> Option<&Slot> {
        self.slots.get(key)?.as_ref()
    }

    pub(crate) fn view<'a>(&'a self, configs: &'a Value) -> NotificationChannels<'a> {
        NotificationChannels {
            index: self,
            configs,
        }
    }

    fn owner<'a>(&self, configs: &'a Value) -> Option<(&'a str, u64)> {
        let first = configs.get(self.first_qq?)?;
        if first.get("enabled").is_some_and(|v| !v.is_boolean()) {
            return None;
        }
        let id = first["id"].as_str().filter(|id| !id.trim().is_empty())?;
        let slot = self.slot(&format!("id:{id}"))?;
        Some((id, slot.revision))
    }

    pub(crate) fn advance(
        &self,
        previous: &Value,
        next: &Value,
        revision: u64,
        open: impl Fn(&Value) -> Result<Value, String>,
    ) -> (Self, bool) {
        let mut updated = Self::build(next, revision);
        for (key, slot) in &mut updated.slots {
            let (Some(old), Some(new)) = (self.slot(key), slot) else {
                continue;
            };
            if same_destination(&previous[old.position], &next[new.position], &open) {
                new.revision = old.revision;
            }
        }
        let owner_changed = match (self.owner(previous), updated.owner(next)) {
            // An invalid first slot still blocks fallback. Preserve its
            // revocation history until a valid, unique identity is restored.
            (None, None) => {
                self.first_qq.and_then(|i| previous.get(i))
                    != updated.first_qq.and_then(|i| next.get(i))
            }
            (before, after) => before != after,
        };
        (updated, owner_changed)
    }
}

/// Borrow the slots and the array they index as a single read-only view.
#[derive(Clone, Copy)]
pub struct NotificationChannels<'a> {
    index: &'a ChannelIndex,
    configs: &'a Value,
}

impl<'a> NotificationChannels<'a> {
    pub fn grants(self) -> impl Iterator<Item = (ChannelGrant, &'a Value)> {
        self.index.slots.iter().filter_map(move |(key, slot)| {
            let slot = slot.as_ref()?;
            let grant = ChannelGrant {
                key: key.clone(),
                revision: slot.revision,
            };
            Some((grant, self.configs.get(slot.position)?))
        })
    }

    pub fn resolve(self, grant: &ChannelGrant) -> Option<&'a Value> {
        let slot = self.index.slot(&grant.key)?;
        if slot.revision != grant.revision {
            return None;
        }
        self.configs.get(slot.position)
    }

    /// An eligible automatic delivery slot is not necessarily a command owner.
    pub fn qq_command(self) -> Option<&'a Value> {
        self.index.owner(self.configs)?;
        self.configs.get(self.index.first_qq?)
    }
}

fn same_destination(
    old: &Value,
    new: &Value,
    open: impl Fn(&Value) -> Result<Value, String>,
) -> bool {
    let same_fields = |a: &Value, b: &Value, public_only: bool| {
        let (Some(a), Some(b)) = (a.as_object(), b.as_object()) else {
            return false;
        };
        let relevant = |k: &str| k != "name" && !(public_only && SECRET_FIELDS.contains(&k));
        a.iter().all(|(k, v)| !relevant(k) || b.get(k) == Some(v))
            && b.keys().all(|k| !relevant(k) || a.contains_key(k))
    };
    if old == new || same_fields(old, new, false) {
        return true;
    }
    // Only a resealed field can differ on disk while still addressing the
    // same recipient. Never open a credential for a public settings change.
    if !same_fields(old, new, true) {
        return false;
    }
    open(old).is_ok_and(|a| open(new).is_ok_and(|b| same_fields(&a, &b, false)))
}

#[cfg(test)]
impl ChannelIndex {
    pub(crate) fn revision(&self, key: &str) -> Option<u64> {
        self.slot(key).map(|slot| slot.revision)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn keys_of(value: &Value) -> Vec<String> {
        let configs = &value["configs"];
        ChannelIndex::build(configs, 0)
            .view(configs)
            .grants()
            .map(|(grant, _)| grant.key.to_string())
            .collect()
    }

    fn primary_qq(value: &Value) -> Option<Value> {
        let configs = &value["configs"];
        let index = ChannelIndex::build(configs, 0);
        index.view(configs).qq_command().cloned()
    }

    #[test]
    fn malformed_slots_do_not_renumber_legacy_channels() {
        let notification = json!({"configs":[42, "bad", [], null, {}, {"id":"ok"}]});
        let keys: Vec<_> = keys_of(&notification);
        assert_eq!(keys, ["legacy:4", "id:ok"]);
    }

    #[test]
    fn ordered_slots_drop_all_duplicates_and_preserve_legacy_positions() {
        for count in [0, 1, 65] {
            let configs: Vec<_> = (0..count).map(|i| json!({"id":i.to_string()})).collect();
            let value = json!({"configs":configs});
            let keys: Vec<_> = keys_of(&value);
            assert_eq!(
                keys,
                (0..count).map(|i| format!("id:{i}")).collect::<Vec<_>>()
            );
        }
        let value = json!({"configs":[{"id":"a"},{"id":"b"},{},{"id":"a"},{"id":"b"},{"id":"a"},{"id":"z"}]});
        assert_eq!(keys_of(&value), ["legacy:2", "id:z"]);
    }

    #[test]
    fn command_owner_must_be_the_first_enabled_qq_with_an_unambiguous_explicit_id() {
        let fallback = json!({"type":"qqBot","id":"other"});
        for invalid in [
            json!({"type":"qqBot"}),
            json!({"type":"qqBot","id":""}),
            json!({"type":"qqBot","id":" "}),
            json!({"type":"qqBot","id":"other"}),
            json!({"type":"qqBot","id":"hook"}),
            json!({"type":"qqBot","id":"malformed","enabled":"false"}),
        ] {
            let value =
                json!({"configs":[42, {"type":"customWebhook","id":"hook"},invalid,fallback]});
            assert!(primary_qq(&value).is_none());
        }
        let value = json!({"configs":[{"type":"qqBot","enabled":false},fallback]});
        assert_eq!(primary_qq(&value).unwrap()["id"], "other");
    }

    #[test]
    fn reordering_renaming_and_changing_enablement_do_not_open_credentials() {
        let a = json!({"id":"a","name":"A","url":"sealed-a"});
        let b = json!({"id":"b","enabled":true,"url":"sealed-b"});
        let old = json!([a, b]);
        let mut next = json!([b, a]);
        next[1]["name"] = json!("renamed");
        next[0]["enabled"] = json!(false);
        let (new, _) = ChannelIndex::build(&old, 0)
            .advance(&old, &next, 5, |_| panic!("unexpected credential lookup"));
        assert_eq!(new.revision("id:a"), Some(0));
        assert_eq!(new.revision("id:b"), Some(5));
    }

    #[test]
    fn resealing_only_opens_changed_credentials_and_errors_revoke_the_grant() {
        let old = json!([{"id":"a","url":"first"},{"id":"b","url":"unchanged"}]);
        let new = json!([{"id":"a","url":"second"},{"id":"b","url":"unchanged"}]);
        let index = ChannelIndex::build(&old, 0);
        let calls = std::cell::Cell::new(0);
        let (resealed, _) = index.advance(&old, &new, 1, |value| {
            assert_eq!(value["id"], "a");
            calls.set(calls.get() + 1);
            Ok(json!({"id":"a","url":"same"}))
        });
        assert_eq!(calls.get(), 2);
        assert_eq!(resealed.revision("id:a"), Some(0));
        let (locked, _) = resealed.advance(&new, &old, 2, |_| Err("locked".into()));
        assert_eq!(locked.revision("id:a"), Some(2));
        assert_eq!(locked.revision("id:b"), Some(0));
    }
}
