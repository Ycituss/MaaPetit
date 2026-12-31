use serde_json::Value;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FishingScene {
    Coast,
    Pond,
    Bazaar,
    SixPond,
}

impl FishingScene {
    pub const ALL: [Self; 4] = [Self::Coast, Self::Pond, Self::Bazaar, Self::SixPond];

    pub const fn task_name(self) -> &'static str {
        match self {
            Self::Coast => "fishing_coastal",
            Self::Pond => "fishing_inland_lake",
            Self::Bazaar => "fishing_bazaar_bridge",
            Self::SixPond => "six_fishing",
        }
    }

    pub const fn entry(self) -> &'static str {
        match self {
            Self::Coast => "Obsyc_CoastalFishing",
            Self::Pond => "Obsyc_InlandLakeFishing",
            Self::Bazaar => "Obsyc_BazaarBridgeFishing",
            Self::SixPond => "Obsyc_SixFishing",
        }
    }

    pub const fn journal(self) -> &'static str {
        match self {
            Self::Coast => "coastal",
            Self::Pond => "inland_lake",
            Self::SixPond => "six_ponds",
            Self::Bazaar => "bazaar_bridge",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgressKind {
    Fishing(FishingScene),
    Tree,
}

pub fn notification_task<'a>(data: &'a Value, instance: &str, task: &str) -> Option<&'a Value> {
    fn unique<'a>(list: &'a Value, id: &str) -> Option<&'a Value> {
        let mut found = list
            .as_array()?
            .iter()
            .filter(|v| !id.is_empty() && v["id"] == id);
        let first = found.next()?;
        found.next().is_none().then_some(first)
    }
    unique(&unique(&data["instances"], instance)?["tasks"], task)
}

fn options(task: &Value) -> Option<(ProgressKind, &Value, Option<&Value>)> {
    use FishingScene::*;
    use ProgressKind::*;
    let name = task["taskName"].as_str()?;
    let kind = if name == "tree_chopping" {
        Tree
    } else {
        Fishing(
            FishingScene::ALL
                .into_iter()
                .find(|scene| scene.task_name() == name)?,
        )
    };
    let values = &task["optionValues"];
    let (toggle, input) = match kind {
        Tree => (
            "TreeChopping_IntervalNotify",
            "TreeChopping_IntervalMinutes",
        ),
        Fishing(Coast) => (
            "CoastalFishing_IntervalNotify",
            "CoastalFishing_IntervalMinutes",
        ),
        Fishing(Pond) => (
            "InlandLakeFishing_IntervalNotify",
            "InlandLakeFishing_IntervalMinutes",
        ),
        Fishing(Bazaar) => (
            "BazaarFishing_IntervalNotify",
            "BazaarFishing_IntervalMinutes",
        ),
        // Accepted route_only is enforced against live SegmentTasks at runtime;
        // saved config edits that native override rejected must not kill an active timer.
        Fishing(SixPond) => ("SixFishing_IntervalNotify", "SixFishing_IntervalMinutes"),
    };
    Some((kind, &values[toggle], values.get(input)))
}

pub fn progress_options(task: &Value) -> Option<(&Value, Option<&Value>)> {
    options(task).map(|(_, toggle, input)| (toggle, input))
}

// Queue selection affects future submissions only. Fishing historically accepts +0030.
pub fn progress_interval(task: &Value) -> Option<(ProgressKind, Duration)> {
    let (kind, toggle, input) = options(task)?;
    if toggle["value"] != true {
        return None;
    }
    let raw = match (kind, input) {
        (ProgressKind::Tree, Some(value)) => value["values"].as_object()?.get("minutes"),
        _ => input.and_then(|value| value["values"].get("minutes")),
    };
    let raw = raw.map_or(Some("30"), Value::as_str)?;
    if kind == ProgressKind::Tree
        && (raw.len() > 4 || raw.starts_with('0') || !raw.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let minutes = raw.parse::<u64>().ok()?;
    (1..=9999)
        .contains(&minutes)
        .then(|| (kind, Duration::from_secs(60 * minutes)))
}

#[test]
fn six_pond_intervals_require_an_enabled_fishing_run() {
    use serde_json::json;
    assert_eq!(FishingScene::Pond.journal(), "inland_lake");
    assert_eq!(FishingScene::SixPond.journal(), "six_ponds");
    let mut task = json!({"taskName":"six_fishing","optionValues":{}});
    assert_eq!(progress_interval(&task), None);
    task["optionValues"]["SixFishing_IntervalNotify"] = json!({"value":true});
    assert_eq!(
        progress_interval(&task),
        Some((
            ProgressKind::Fishing(FishingScene::SixPond),
            Duration::from_secs(1800)
        ))
    );
    // Saved route_only applies to future submissions; live runs gate on SegmentTasks.
    task["optionValues"]["SixFishing_RouteOnly"] = json!({"value":true});
    assert_eq!(
        progress_interval(&task),
        Some((
            ProgressKind::Fishing(FishingScene::SixPond),
            Duration::from_secs(1800)
        ))
    );
}

#[test]
fn intervals_match_editor() {
    use serde_json::json;
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("../../../../tests/notificationIntervals.json")).unwrap();
    for case in cases {
        let prefix = case["prefix"].as_str().unwrap();
        let mut task = json!({"taskName": case["taskName"], "optionValues": {}});
        let options = &mut task["optionValues"];
        options[format!("{prefix}_IntervalNotify")] = json!({"value":true});
        if let Some(raw) = case.get("minutes") {
            options[format!("{prefix}_IntervalMinutes")] = json!({"values":{"minutes":raw}});
        }
        assert_eq!(
            progress_interval(&task).map(|(_, d)| d.as_secs() / 60),
            case["expected"].as_u64(),
            "{case}"
        );
    }
}
