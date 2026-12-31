//! What a scan of the game read, as it comes to the record it is for: whose it is, which scan it was, since when, and what
//! became of it. The same for every scan, whatever it read: the module of the record opens it here (`Found::open`), says what
//! the finds make of it and saves that (`Opened::put`), and hands back the receipt (`Opened::kept`). Whether anything is to be
//! saved at all is decided here: nobody else has the lock for it, and nobody else can write a receipt.
//!
//! It stands below the records, which take it in, and below `scan_reports`, which hands it to them.
use std::path::Path;

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{Map, Value};

use super::account_files::{certain_key, during, now, several_known, AccountFiles, LockedFiles};
use super::account_rules::DEFAULT_KEY;
use super::entries::{Entries, Form};

/// Why a report is refused. What does not read in it is not quoted: it may be the account.
pub(super) const BAD_REPORT: &str = "扫描报告格式无效。";

/// What a scan found, for the record it goes into.
pub(super) struct Found {
    /// Tells it from all others.
    pub session: String,
    /// Whose game it was, settled when the scan started. It goes to nobody else, whatever the client shows by now.
    pub account: String,
    /// The game showed that. Else it is the account the client treats as the current one.
    pub certain: bool,
    /// When it began. What the player changed since is newer than what it read (`Entries::touched`).
    pub since: String,
    /// It did not come to its end. A scan looks for the UID once more when it is done, and this one did not.
    pub broke_off: bool,
    /// When it was over, if no host was there to take it in at once.
    pub left_at: Option<String>,
    /// What only this report has.
    pub fields: Map<String, Value>,
}

/// The record that a scan goes into, for whoever puts it in.
pub(super) struct Opened<'a> {
    /// Whose it is.
    pub account: String,
    /// What it held before, with the scan noted as the last one. Touched is in there only what was since the scan began.
    pub entries: Entries,
    /// The time the finds are recorded with (`Found::at`).
    pub at: String,
    /// What the receipt says besides, where there is anything to say (`Kept`).
    pub unsaved: Vec<Unsaved>,
    pub marked: usize,
    /// They are not in there yet. Else whoever took them in did not come to write the receipt.
    new: bool,
    locked: LockedFiles<'a>,
    files: &'static AccountFiles,
}

impl Opened<'_> {
    /// Put the finds in: `put` gets the lock, the account, the entries and the time, and saves what comes of it. It is not asked, and
    /// `None` is the answer, when they are in there already.
    pub fn put<T, E: Into<NotKept>>(
        &mut self,
        put: impl FnOnce(&LockedFiles, &str, &mut Entries, &str) -> Result<T, E>,
    ) -> Result<Option<T>, NotKept> {
        if !self.new {
            return Ok(None);
        }
        put(&self.locked, &self.account, &mut self.entries, &self.at).map(Some).map_err(E::into)
    }

    /// The receipt, once the record is saved: the first record of an account makes it known.
    pub fn kept(self) -> Result<Kept, NotKept> {
        let in_use = self.files.shown_key(self.locked.root, None)? == self.account;
        Ok(Kept { account: self.account, in_use, unsaved: self.unsaved, marked: self.marked })
    }
}

impl Found {
    /// Open the record of the account whose game it was, unless something speaks against taking it in there.
    pub fn open<'a>(&self, root: &'a Path, files: &'static AccountFiles, form: &Form) -> Result<Opened<'a>, NotKept> {
        let locked = files.lock(root)?;
        let account = files.changed_key(root, &self.account)?;
        let mut entries = files.open(&locked, &account, form)?;
        let new = entries.last_scan.as_ref() != Some(&self.session);
        if new {
            self.may_go_in(root, entries.updated_at.as_deref())?;
        }
        entries.last_scan = Some(self.session.clone());
        let at = self.at();
        entries.keep_touched(|changed| during(changed, &self.since, &at));
        Ok(Opened { account, entries, at, unsaved: Vec::new(), marked: 0, new, locked, files })
    }

    /// Into a record that was changed last at this time.
    ///
    /// What a scan found takes the place of what is there. So it has to be certain whose it is: the game showed that, or there is no other account
    /// it could be. With several the one that the client goes on with is a guess, and it is known here for no more than that.
    fn may_go_in(&self, root: &Path, updated_at: Option<&str>) -> Result<(), NotKept> {
        let left_over = self.left_at.is_some();
        // In seconds: of a change in the same one nobody knows whether it came before.
        if left_over && updated_at >= self.left_at.as_deref() {
            return Err(NotKept::Outdated);
        }
        let somebody_else = || certain_key(root).as_deref().unwrap_or(DEFAULT_KEY) != self.account;
        if !self.certain && (self.broke_off || several_known(root) || left_over && somebody_else()) {
            return Err(NotKept::Unsure);
        }
        Ok(())
    }

    /// The time its finds are recorded with: when it was over. One that has just ended is as new as anything that was
    /// saved before it, so this is to be asked under the lock of the record.
    pub fn at(&self) -> String {
        self.left_at.clone().unwrap_or_else(now)
    }

    /// The fields as `T` has them. A field that `T` does not know is refused: nobody would read it.
    pub fn read<T: DeserializeOwned>(&mut self) -> Result<T, String> {
        serde_json::from_value(Value::Object(std::mem::take(&mut self.fields))).map_err(|_| BAD_REPORT.into())
    }

    /// One that began after all that was changed so far, and is over just now.
    #[cfg(test)]
    pub fn now(account: &str, certain: bool, fields: Map<String, Value>) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let session = format!("{:032x}", NEXT.fetch_add(1, Ordering::Relaxed));
        Self { session, account: account.to_string(), certain, since: "9999-12-31T00:00:00Z".into(), broke_off: false, left_at: None, fields }
    }
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

/// The receipt: what a scan found is in the record of this account. A client gets it as the `outcome` `"saved"`.
#[derive(Debug, PartialEq, Serialize)]
#[serde(tag = "outcome", rename = "saved")]
pub(super) struct Kept {
    account: String,
    /// It is the one the client shows by itself.
    in_use: bool,
    /// The parts that are not in it, although the others are.
    unsaved: Vec<Unsaved>,
    /// How many things are newly marked as collected by it.
    #[serde(skip_serializing_if = "is_zero")]
    marked: usize,
}

/// A part of what a scan found that did not get into the record, for a client to say in its own words (`bag.unsaved` in its texts).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Unsaved {
    /// What is known of them already does not read.
    Ingredients,
    /// The marks of what was seen do not read, or could not be saved.
    Marks,
}

impl Unsaved {
    /// The same for the log of a run that no page watches.
    fn lost(self) -> &'static str {
        match self {
            Self::Ingredients => "食材没有存下来，原来的库存记录读不出来，在灶台完整扫描一次库存可以恢复",
            Self::Marks => "看到的没有在图鉴里标成已收集，这个账号的收集标记读不出来或者存不下",
        }
    }
}

/// Why it is in no record, for a client to say in its own words.
#[derive(Debug, PartialEq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub(super) enum NotKept {
    /// The record shows that it was somebody else's game.
    Mismatch,
    /// The game never showed whose it was, and nobody can say it any more.
    Unsure,
    /// No host was there when it ended, and the record was changed since.
    Outdated,
    /// There is nothing to save: nothing was found, or the scan did not come to its end and counts only as a whole.
    Nothing,
    /// The player stopped the task. What was read until then may be anything.
    Stopped,
    /// It could not be saved.
    Failed { reason: String },
}

impl Kept {
    /// All of it is in the record, and there is nothing else to say.
    #[cfg(test)]
    pub fn whole(account: &str, in_use: bool) -> Self {
        Self { account: account.into(), in_use, unsaved: Vec::new(), marked: 0 }
    }

    /// What of it is missing in the record, for the log of a run that no page watches.
    pub fn lost(&self) -> Option<String> {
        let parts: Vec<&str> = self.unsaved.iter().map(|part| part.lost()).collect();
        (!parts.is_empty()).then(|| format!("{}。", parts.join("；")))
    }
}

impl<T: Into<String>> From<T> for NotKept {
    fn from(reason: T) -> Self {
        Self::Failed { reason: reason.into() }
    }
}

impl NotKept {
    /// The same for the log of a run that no page watches. That it was stopped, or found nothing, the task has said itself.
    pub fn lost(&self) -> Option<&str> {
        match self {
            Self::Nothing | Self::Stopped => None,
            Self::Mismatch => Some("和这个账号的记录对不上，可能是别的账号。"),
            Self::Unsure => Some("没有读到 UID，说不准是哪个账号的。"),
            Self::Outdated => Some("记录在那以后改过。"),
            Self::Failed { reason } => Some(reason),
        }
    }
}
