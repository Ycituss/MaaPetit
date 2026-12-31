//! Where the ingredients stood before there was a backpack, up to v0.3.0-beta.4: in the file of the cooking record, as its
//! `inventory`. They are read there as long as the backpack has none of its own, and leave with the first change to them or to
//! the cooking record. Nothing else knows of that place but the cooking record, which passes over it.
use std::path::Path;

use serde_json::{Map, Value};

use super::ingredients::Ingredients;
use crate::account_files::{LockedFiles, COOKING};

pub(crate) const PLACE: &str = "inventory";

/// The file of the cooking record. One of another version may mean something else by that name.
fn file_of_then(root: &Path, key: &str) -> Result<Option<Map<String, Value>>, String> {
    match COOKING.file(root, key)? {
        Some(Value::Object(file)) if file.get("schema_version").is_some_and(|version| version == 1) => Ok(Some(file)),
        Some(_) => Err(COOKING.invalid.into()),
        None => Ok(None),
    }
}

/// `None` when nothing is left there. When nobody can say, that is the reason.
pub(super) fn ingredients(root: &Path, key: &str) -> Result<Option<Ingredients>, String> {
    let left = file_of_then(root, key)?.and_then(|mut file| file.remove(PLACE)).filter(|left| !left.is_null());
    left.map(|left| Ingredients::parse(&left).ok_or_else(|| COOKING.invalid.to_string())).transpose()
}

/// They are in the backpack now. Where they cannot be taken out here, nobody looks at them any more.
pub(super) fn clear(locked: &LockedFiles, key: &str) {
    let Ok(Some(mut file)) = file_of_then(locked.root, key) else { return };
    if file.remove(PLACE).is_some() {
        if let Err(error) = COOKING.save(locked, key, &Value::Object(file)) {
            log::warn!("{error}");
        }
    }
}
