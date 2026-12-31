//! The records that the host keeps and the clients edit: which there are, and the one way in for the desktop and the web. Where
//! each is and whose it is, is said in `account_files`, what they have in common in `entries`, and what one holds, and how it is
//! changed, in its own module.
use std::path::Path;

use serde_json::{json, Map, Value};

use super::account_files::{with_data_dir, AccountFiles, LockedFiles};
use super::account_rules::requested_key;
use super::entries::{Entries, Form};

/// Makes the changes to the entries of an account, and saves them. An error leaves the files as they were.
type Update = fn(&LockedFiles, &str, &mut Entries, &Map<String, Value>) -> Result<(), String>;

macro_rules! records {
    ($($record:ident,)+) => {
        /// A record. Its name is the same everywhere: what the clients ask for, its module, and its case in
        /// `tests/fixtures/records`.
        #[derive(Clone, Copy, Debug, serde::Deserialize)]
        #[allow(non_camel_case_types)]
        pub enum AccountRecord {
            $($record,)+
        }

        impl AccountRecord {
            pub const ALL: &'static [Self] = &[$(Self::$record,)+];

            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$record => stringify!($record),)+
                }
            }

            /// Where it is kept, what its file looks like, and how it is changed.
            fn source(self) -> (&'static AccountFiles, &'static Form, Update) {
                match self {
                    $(Self::$record => (&crate::$record::FILES, &crate::$record::FORM, crate::$record::update),)+
                }
            }
        }
    };
}

// A new record is its module, a line here, and where it is in `account_files`.
records! {
    backpack,
    cooking,
    ingredient_groups,
    marks,
    neighbors,
    wishlist,
}

impl AccountRecord {
    /// What a client gets: whose record it is, what it holds, and the accounts it can ask for, `shown` among them. `key` is whose file that
    /// is: all accounts can have one together, or this one the record that was made before any was known. For the pages it is the record
    /// of the account they asked for, so that the records they show side by side say of themselves that they belong together.
    fn told(self, root: &Path, account: &str, key: &str, entries: &Entries, shown: &str) -> Result<Value, String> {
        let (files, form, _) = self.source();
        let mut told = (form.told)(form, entries, root, key)?;
        told.insert("account_key".into(), json!(account));
        told.insert("accounts".into(), files.accounts(root, shown).into());
        Ok(Value::Object(told))
    }

    /// For a page: when nobody knows the account that it names, it is the record of the one in use.
    pub(super) fn read(self, root: &Path, account_key: Option<&str>) -> Result<Value, String> {
        let (files, form, _) = self.source();
        let locked = files.lock(root)?;
        let account = files.shown_for(root, account_key)?;
        let key = files.changed_key(root, &account)?;
        let entries = files.open(&locked, &key, form)?;
        files.take_over(&locked, &key)?;
        self.told(root, &account, &key, &entries, &account)
    }

    /// For whoever is about to change the record of the account named: what `update` starts from. To ask makes nobody known, so an account
    /// that is new here is none that a client can ask for as yet.
    pub(super) fn read_to_change(self, root: &Path, account_key: &str) -> Result<Value, String> {
        let (files, form, _) = self.source();
        let locked = files.lock(root)?;
        let key = files.changed_key(root, account_key)?;
        let entries = files.open(&locked, &key, form)?;
        self.told(root, account_key, &key, &entries, &files.shown_for(root, None)?)
    }

    /// The record after the changes, which are for the account named.
    pub(super) fn update(self, root: &Path, account_key: &str, changes: &Map<String, Value>) -> Result<Value, String> {
        let (files, form, update) = self.source();
        let locked = files.lock(root)?;
        let key = files.changed_key(root, account_key)?;
        let mut entries = files.open(&locked, &key, form)?;
        update(&locked, &key, &mut entries, changes)?;
        self.told(root, account_key, &key, &entries, account_key)
    }
}

/// Why a record is not shown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AccountRecordError {
    /// What the request names is no account.
    InvalidAccount(String),
    Unreadable(String),
}

impl std::fmt::Display for AccountRecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidAccount(reason) | Self::Unreadable(reason) => f.write_str(reason),
        }
    }
}

impl std::error::Error for AccountRecordError {}

/// The record of one account; without a key, of the account in use. `to_change`: what a change for the account named starts from, also when
/// it is new here. Else a page wants to show it.
pub async fn get_account_record(
    record: AccountRecord,
    account_key: Option<String>,
    to_change: bool,
) -> Result<Value, AccountRecordError> {
    let key = requested_key(account_key.as_deref()).map_err(AccountRecordError::InvalidAccount)?;
    let told = with_data_dir(move |root| match key {
        Some(key) if to_change => record.read_to_change(root, &key),
        key => record.read(root, key.as_deref()),
    });
    told.await.map_err(AccountRecordError::Unreadable)
}

/// Apply the changes, then call `notify` so other clients reload: one record can say something of another one, so they reload all.
pub async fn update_account_record(
    notify: impl FnOnce(),
    record: AccountRecord,
    account_key: String,
    changes: Map<String, Value>,
) -> Result<Value, String> {
    let told = with_data_dir(move |root| record.update(root, &account_key, &changes)).await?;
    notify();
    Ok(told)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::make_temp_root;

    const FIRST: &str = "CN:100000001";
    const SECOND: &str = "CN:100000002";

    #[test]
    fn the_record_of_every_account_can_be_asked_for() {
        let settled = |id: &str| json!({ "settled": { id: true } });
        let wished = |id: &str| json!({ id: { "count": 1 } });
        let ticked = |handbook: &str| json!({ "ticked": { handbook: { "1": true } } });
        for (record, holds, one, two, second) in [
            (AccountRecord::marks, "marks", ticked("creature"), ticked("flower"), "flower"),
            (AccountRecord::neighbors, "settled", settled("heyu"), settled("tika"), "tika"),
            (AccountRecord::wishlist, "wishes", wished("1001"), wished("1002"), "1002"),
        ] {
            let root = make_temp_root("records-asked");
            let read = |key: Option<&str>| record.read(&root, key).unwrap();
            let change = |key: &str, changes: &Value| record.update(&root, key, changes.as_object().unwrap()).unwrap();
            let sign_in = |key: &str| {
                let index = root.join("config/accounts/index.json");
                std::fs::create_dir_all(index.parent().unwrap()).unwrap();
                std::fs::write(index, json!({ "active_game_account": key }).to_string()).unwrap();
            };
            let know = |uid: &str| {
                let file = root.join(format!("config/accounts/CN/{uid}.json"));
                std::fs::create_dir_all(file.parent().unwrap()).unwrap();
                std::fs::write(file, "{}").unwrap();
            };
            let listed = |seen: &Value| -> Vec<(String, bool)> {
                let account = |entry: &Value| (entry["key"].as_str().unwrap().into(), entry["is_active"] == true);
                seen["accounts"].as_array().unwrap().iter().map(account).collect()
            };
            let names = |seen: &Value| -> Vec<String> { seen[holds].as_object().unwrap().keys().cloned().collect() };
            let nobody = json!([{ "key": "default", "uid": null, "is_active": false }]);
            assert_eq!(read(None)["accounts"], nobody);
            let first = names(&change("default", &one));
            // Asking for an account nothing is known of gives it nothing: the usual record is shown.
            assert_eq!(read(Some(FIRST))["account_key"], "default");
            assert!(record.source().0.path(&root, "default").exists() && !record.source().0.path(&root, FIRST).exists());
            know("100000001");
            assert_eq!(names(&change(FIRST, &json!({}))), first);
            assert_eq!(listed(&read(None)), [(FIRST.into(), false)]);
            know("100000002");
            change(SECOND, &two);
            // Nothing says who plays: the first one with a record is shown, and the other one is there as well.
            let seen = read(None);
            assert_eq!(seen["account_key"], FIRST);
            assert_eq!(listed(&seen), [(FIRST.into(), false), (SECOND.into(), false)]);
            let seen = read(Some(SECOND));
            assert_eq!((&seen["account_key"], names(&seen)), (&json!(SECOND), vec![second.to_string()]));
            sign_in(SECOND);
            assert_eq!(read(None)["account_key"], SECOND);
            let seen = read(Some(FIRST));
            assert_eq!((&seen["account_key"], names(&seen)), (&json!(FIRST), first));
            assert_eq!(listed(&seen), [(SECOND.into(), true), (FIRST.into(), false)]);
            assert!(record.read(&root, Some("CN:../x")).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}
