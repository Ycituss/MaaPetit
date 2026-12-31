type HarvestPanel = (Vec<(String, String)>, Vec<String>);

// Only the committed snapshot supplies counts. Translations never carry totals.
pub fn harvest_panel(h: &serde_json::Value, copy: &serde_json::Value) -> Option<HarvestPanel> {
    if !h["caught"].as_bool()? {
        return Some((vec![], vec![copy["attempt"].as_str()?.to_owned()]));
    }
    let mut metrics = Vec::with_capacity(5);
    for (i, key) in ["catches", "species", "purple", "gold", "radiant"]
        .iter()
        .enumerate()
    {
        let label = copy["metricLabels"][i].as_str()?;
        if label.len() > 128 {
            return None;
        }
        metrics.push((label.to_owned(), h[*key].as_u64()?.to_string()));
    }
    let top = h["top"].as_array()?;
    if top.len() > 4 || top.len() != copy["rankNames"].as_array()?.len() {
        return None;
    }
    let mut rows = Vec::with_capacity(top.len());
    for (i, row) in top.iter().enumerate() {
        let name = copy["rankNames"][i].as_str()?;
        rows.push(format!("{}.   {}   × {}", i + 1, name, row[1].as_u64()?));
    }
    Some((metrics, rows))
}

#[cfg(test)]
#[test]
fn harvest_uses_committed_counts_only() {
    use serde_json::json;
    let copy = json!({"metricLabels":["session","species","purple","gold","radiant"],
        "rankNames":["starfish"], "attempt":"attempt"});
    let mut h = json!({"caught":true,"catches":3,"species":1,"purple":0,"gold":1,
        "radiant":0,"top":[["海星",3]]});
    let (metrics, rows) = harvest_panel(&h, &copy).unwrap();
    assert_eq!(metrics[0].1, "3");
    assert_eq!(rows, ["1.   starfish   × 3"]);
    h["gold"] = json!(-1);
    assert!(harvest_panel(&h, &copy).is_none());
    h["caught"] = json!(false);
    assert_eq!(
        harvest_panel(&h, &copy),
        Some((vec![], vec!["attempt".into()]))
    );
}
