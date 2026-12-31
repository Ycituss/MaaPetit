//! Each launch owns its own latest cumulative snapshot. Never sum repeated messages.
use serde::Deserialize;
use tokio::sync::watch;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case", tag = "unit", content = "count")]
pub enum TreeCount {
    Points(u32),
    Actions(u32),
    Confirmed(u32),
}

#[derive(Clone, Copy, Deserialize)]
pub(crate) struct Snapshot {
    task: i64,
    #[serde(flatten)]
    value: TreeCount,
}

impl Snapshot {
    pub(crate) fn for_task(self, id: i64) -> Option<TreeCount> {
        (id == self.task).then_some(self.value)
    }
}

const PREFIX: &str = "__OBSYC_TREE_COUNT_V1__";

pub(crate) fn consume(line: &str, tx: &watch::Sender<Option<Snapshot>>) -> bool {
    let Some(data) = line.strip_prefix(PREFIX) else {
        return false;
    };
    if data.len() <= 160 {
        if let Ok(snapshot) = serde_json::from_str::<Snapshot>(data) {
            if snapshot.task > 0 {
                tx.send_replace(Some(snapshot));
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cumulative_counts_are_native_task_scoped_and_typed() {
        let (tx, rx) = watch::channel(None);
        for (unit, value) in [
            ("points", TreeCount::Points(3)),
            ("actions", TreeCount::Actions(3)),
            ("confirmed", TreeCount::Confirmed(3)),
        ] {
            let data = serde_json::json!({"task":7,"unit":unit,"count":3});
            for _ in 0..2 {
                assert!(consume(&format!("{PREFIX}{data}"), &tx));
            }
            assert_eq!(rx.borrow().unwrap().for_task(7), Some(value));
            assert_eq!(rx.borrow().unwrap().for_task(8), None);
        }
        for data in [
            r#"{"task":7,"unit":"points","count":-1}"#,
            r#"{"task":7,"unit":"wood","count":8}"#,
        ] {
            assert!(consume(&format!("{PREFIX}{data}"), &tx));
            assert_eq!(
                rx.borrow().unwrap().for_task(7),
                Some(TreeCount::Confirmed(3))
            );
        }
    }
}
