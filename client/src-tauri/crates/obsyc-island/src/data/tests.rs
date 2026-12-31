use super::*;
use crate::Capsule;
fn fixture() -> Value {
    let sessions:Vec<_>=(0..4).map(|i|json!({"mode":"inland_lake","session_id":format!("s{i}"),"meta":{"obsyc_run_id":format!("run{i}"),"target_quality":"all","patrol_strategy":if i<2{"white_line"}else{"inner_bank"},"cast_strategy":"adaptive_flick"},
 "started_at":format!("2026-12-20T1{i}:00:00+08:00"),"duration_secs":300,"app_version":if i<2{"0.3.0"}else{"0.3.1"},
 "casts":if i<2{10}else{20},"catches":if i<2{8}else{10},"escaped":1,"timeouts":2,"status":"finished","hourly":{"13":{"active_secs":300,"catches":10}}})).collect();
    json!({"stats":{"days":{"2026-12-20":{"sessions":sessions,"summary":{"catches":36}}}}})
}
fn view(sel: Selection, run: &str) -> Value {
    project(
        &fixture(),
        &json!({"theme":"dark","more":"more","unpriced":"—","words":{"countUnit":"条","perHour":"/时","seriesCatches":"钓鱼数","seriesFails":"失败数"}}),
        sel,
        Some(run),
        true,
        DateTime::parse_from_rfc3339("2026-12-20T13:00:00+08:00")
            .unwrap()
            .to_utc(),
    )
}
#[test]
fn consecutive_tasks_only_see_their_own_session() {
    let mut doc = fixture();
    let day = &mut doc["stats"]["days"]["2026-12-20"];
    day["sessions"][3]["meta"]["obsyc_task_id"] = json!(11);
    assert!(owned_task(day, "run3", Some(12)).is_none());
    let now = DateTime::parse_from_rfc3339("2026-12-20T13:00:00+08:00").unwrap().to_utc();
    let cfg = json!({"ownerTask":12, "words":{"countUnit":"条"}});
    let view = |doc: &Value| project(doc, &cfg, Selection::default(), Some("run3"), true, now);
    assert_eq!(view(&doc)["values"][0], "0条");
    doc["stats"]["days"]["2026-12-20"]["sessions"].as_array_mut().unwrap().push(json!({
        "meta":{"obsyc_run_id":"run3","obsyc_task_id":12},"catches":2,"status":"running"
    }));
    assert_eq!(view(&doc)["values"][0], "2条");
    let mut shore = beach_fixture();
    let now = now + Duration::days(1);
    let row = &mut shore["stats"]["kinds"]["shore"]["days"]["2026-12-21"]["sessions"][3];
    row["meta"]["obsyc_task_id"] = json!(11);
    let waiting = project_beachcombing(&shore, &cfg, Selection::default(), Some("brun3"), true, now);
    assert_eq!(waiting["values"][0], "0只");
}

#[test]
fn legacy_hours_are_added_once_alongside_recorded_buckets() {
    for hour in [10, 11] {
        let doc = json!({"hourly":{"11":{"catches":3,"active_secs":300}},"sessions":[
            {"started_at":format!("2026-12-20T{hour}:00:00+08:00"),"duration_secs":300,"catches":5},
            {"hourly":{"11":{"catches":3,"active_secs":300}}}
        ]});
        let bins = hourly(&doc, true, 8);
        assert_eq!(bins.iter().map(|b| b[3]).sum::<f64>(), 8.);
        assert_eq!(bins.len(), if hour == 10 { 2 } else { 1 });
    }
}

#[test]
fn unnamed_catch_replaces_previous_notice_and_keeps_ledger_rarity_totals() {
    let summary = json!({"catches":2,"purple_catches":1,"gold_rarity_catches":1});
    let last = json!({"time":"2026-12-20T11:01:00+08:00","name":"","rarity":"normal"});
    let mut row = summary.clone();
    row["last_catch"] = last;
    row["fish"] = json!({"金鱼":1});
    row["fish_rarity"] = json!({"金鱼":"gold"});
    row["meta"] = json!({"obsyc_run_id":"a"});
    let doc = json!({"stats":{"days":{"2026-12-20":{
        "summary":summary,"fish":row["fish"],"fish_rarity":row["fish_rarity"],
        "sessions":[{"last_catch":{"name":"旧鱼","rarity":"gold"}},row]
    }}}});
    let now = DateTime::parse_from_rfc3339("2026-12-20T13:00:00+08:00").unwrap().to_utc();
    for today in [true, false] {
        let sel = Selection { today, tab:2, ..Default::default() };
        let frame = project(&doc, &json!({}), sel, Some("a"), true, now);
        assert_eq!(frame["catchNotice"]["label"], "");
        assert_eq!(frame["speciesPanel"]["total_catches"], 2);
        assert_eq!(frame["speciesPanel"]["purple_total"], 1);
        assert_eq!(frame["analysis"]["versions"][0]["purpleCatches"], 1.);
    }
}

#[test]
fn new_catch_counts_as_a_successful_reel() {
    for outcome in ["caught", "new_catch", "timeout"] {
        let mut frame = Capsule::default();
        let packet = json!({"phase":"reeling","fishing":{"reel":{"line_state":"done","outcome":outcome}}});
        live::apply(&mut frame, &packet, &json!({}));
        assert_eq!(frame.progress == 1., outcome != "timeout");
        assert_eq!(frame.accent == 0x34d399, outcome != "timeout");
    }
}

#[test]
fn strategy_selection_follows_the_pond_when_sessions_reorder() {
    let mut doc = fixture();
    let days = &mut doc["stats"]["days"];
    let rows = &mut days["2026-12-20"]["sessions"];
    rows[3]["status"] = json!("running");
    rows[2]["mode"] = json!("coastal");
    let mut sel = Selection { tab: 3, ..Default::default() };
    let first = analysis::panel(days, &json!({}), sel);
    assert_eq!(first["strategy"]["scopes"][1], "鱼塘 · 全部鱼影");
    sel.scope = first["strategy"]["scope_ids"][1].as_u64().unwrap() as u32;
    sel.view = 3;
    days["2026-12-20"]["sessions"][3]["status"] = json!("completed");
    let second = analysis::panel(days, &json!({}), sel);
    assert_eq!(second["filters"][0], "鱼塘 · 全部鱼影");
    assert_eq!(second["strategy"]["scope"], 0);
    assert_eq!(second["strategy"]["view"], 3);
}

#[test]
fn six_pond_scope_survives_reordering_with_an_identical_pond_target() {
    for (quality, label, id) in [
        ("all", "全部鱼影", 1),
        ("gold_priority", "金边优先", 2),
        ("gold_only", "仅金边", 3),
    ] {
        let mut doc = fixture();
        let days = &mut doc["stats"]["days"];
        let rows = &mut days["2026-12-20"]["sessions"];
        for row in rows.as_array_mut().unwrap() {
            row["meta"]["target_quality"] = json!(quality);
        }
        rows[0]["mode"] = json!("coastal");
        rows[1]["mode"] = json!("six_ponds");
        rows[1]["meta"]["patrol_strategy"] = json!("six_ponds");
        rows[3]["mode"] = json!("six_ponds");
        rows[3]["meta"]["patrol_strategy"] = json!("six_ponds");
        rows[3]["status"] = json!("running");

        let mut sel = Selection { tab: 3, view: 3, ..Default::default() };
        let first = analysis::panel(days, &json!({}), sel);
        assert_eq!(first["strategy"]["scope_ids"], json!([id + 3, id + 6, id]));
        sel.scope = first["strategy"]["scope_ids"][1].as_u64().unwrap() as u32;
        days["2026-12-20"]["sessions"][3]["status"] = json!("completed");

        let six = analysis::panel(days, &json!({}), sel);
        assert_eq!(six["strategy"]["scope_ids"], json!([id + 6, id + 3, id]));
        assert_eq!(six["filters"][0], format!("双排六池 · {label}"));
        assert_eq!(six["strategy"]["scope"], 0);
        assert_eq!(six["strategy"]["count"], 2);
        assert_eq!(six["strategy"]["rows"][0][1], "双排六池塘 × 甩狙 2.0");

        sel.scope = first["strategy"]["scope_ids"][0].as_u64().unwrap() as u32;
        let pond = analysis::panel(days, &json!({}), sel);
        assert_eq!(pond["filters"][0], format!("鱼塘 · {label}"));
        assert_eq!(pond["strategy"]["scope"], 1);
        assert_eq!(pond["strategy"]["count"], 1);
        assert_eq!(pond["strategy"]["rows"][0][1], "分段环塘内岸 × 甩狙 2.0");
    }
}

#[test]
fn beach_rates_exclude_untracked_attempts_and_prices_follow_radiant_policy() {
    let days = json!({"2026-12-21":{"sessions":[
        {"mode":"assist","catches":10,"duration_secs":600},
        {"mode":"beachcombing","catches":6,"duration_secs":600,"meta":{"attempts":10,"unconfirmed":2}}
    ]}});
    let mut cfg = beach_config();
    let sel = Selection { tab: 2, ..Default::default() };
    let panel = analysis::panel_beachcombing(&days, &cfg, sel);
    let mut versions = crate::comparison::Versions::default();
    let list = versions.visible_for(&panel["versions"], &mut 0, true, vec![]).unwrap();
    assert!(list.cards[0].summary.contains("16 只"));
    assert!(list.cards[0].detail.contains("捕获率 60.0%  未确认率 20.0%"));
    let row = json!({"species":{"椰子螺":2},"radiant_species":{"椰子螺":1}});
    cfg["weights"] = json!([1,0,0]);
    assert_eq!(prices::history_shore(&row, &cfg), 100.);
    cfg["sellRadiant"] = json!(true);
    assert_eq!(prices::history_shore(&row, &cfg), 300.);
}

#[test]
fn isolates_accounts_sessions_and_hourly_data() {
    let sel = Selection::default();
    let frame = view(sel, "run3");
    let c: Capsule = serde_json::from_value(frame.clone()).unwrap();
    assert_eq!(c.values, ["10条", "120.0/时", "120.0/时", "—"]);
    assert_eq!(frame["trend"][0][3], 10.0);
    assert_eq!(frame["trend"][0][4], 3.0);
    assert_eq!(view(sel, "different")["values"][0], "0条");
    assert_eq!(
        view(Selection { today: true, ..sel }, "run3")["values"][0],
        "36条"
    );
    assert!(!frame.to_string().contains("run3"));
}
#[test]
fn sessions_filters_and_version_totals() {
    let sel = Selection {
        tab: 1,
        ..Default::default()
    };
    let v = view(sel, "run3");
    assert_eq!(v["analysis"]["history"]["count"], 4);
    assert_eq!(v["analysis"]["history"]["recent"][3]["key"], 0);
    assert_eq!(v["analysis"]["pair"][0]["catches"], 10.);
    assert!(view(Selection { mode: 1, ..sel }, "run3")["analysis"]["pair"].is_null());
    let v = view(Selection { tab: 2, ..sel }, "run3");
    assert_eq!(v["analysis"]["versions"][0]["title"], "v0.3.1");
    assert_eq!(v["analysis"]["versions"][0]["validSeconds"], 600.);
    assert_eq!(v["analysis"]["versions"][1]["validCatches"], 16.);
}
#[test]
fn strategy_chooses_observed_pairs_only() {
    for (goal, name) in [(0, "分段环塘内岸"), (1, "白线寻路")] {
        let v = view(
            Selection {
                tab: 3,
                goal,
                ..Default::default()
            },
            "run3",
        );
        let s = &v["analysis"]["strategy"];
        assert!(s["candidates"][0]["name"]
            .as_str()
            .unwrap()
            .starts_with(name));
        assert_eq!(s["candidates"].as_array().unwrap().len(), 2);
        assert!(crate::strategy::recommend(s, &mut 0).is_some());
    }
}
#[test]
fn six_ponds_filter_separates_new_sessions_from_legacy_pond_rows() {
    let mut stats = fixture();
    let days = &mut stats["stats"]["days"];
    let sessions = &mut days["2026-12-20"]["sessions"];
    sessions[2]["meta"]["patrol_strategy"] = json!("six_ponds");
    sessions[3]["mode"] = json!("six_ponds");
    sessions[3]["meta"]["patrol_strategy"] = json!("six_ponds");
    let mut sel = Selection { tab: 1, mode: 5, ..Default::default() };
    sel.change(4);
    let panel = analysis::panel(days, &json!({}), sel);
    assert_eq!(panel["filters"][0], "六池");
    assert_eq!(panel["history"]["count"], 1);
    sel.change(4);
    assert_eq!(sel.mode, 0);
    sel.mode = 3;
    let pond = analysis::panel(days, &json!({}), sel);
    assert_eq!(pond["history"]["count"], 3);
}

#[test]
fn six_ponds_is_grouped_by_route_and_observed_pair() {
    let mut stats = fixture();
    let sessions = &mut stats["stats"]["days"]["2026-12-20"]["sessions"];
    for row in sessions.as_array_mut().unwrap() {
        row["meta"]["patrol_strategy"] = json!("six_ponds");
    }
    for (view, name) in [(1, "双排六池塘"), (3, "双排六池塘 × 甩狙 2.0")] {
        let frame = project(
            &stats,
            &json!({}),
            Selection { tab: 3, view, ..Default::default() },
            Some("run3"),
            true,
            DateTime::parse_from_rfc3339("2026-12-20T13:00:00+08:00")
                .unwrap()
                .to_utc(),
        );
        assert_eq!(frame["analysis"]["strategy"]["rows"][0][1], name);
    }
}

#[test]
fn weighted_soup_leaves_cheapest_and_excludes_radiant() {
    let mut c = json!({"weights":[1,0,0],"multiplier":2,"prices":{"a":{"soup":true,"prices":[1,2,3]},"b":{"soup":true,"prices":[10,20,30]}}});
    let doc = json!({"fish":{"a":1,"b":3},"radiant_fish":{"b":1}});
    assert_eq!(prices::estimate(&doc, &Value::Null, &c).0, "≈41");
    c["sellRadiant"] = json!(true);
    assert_eq!(prices::estimate(&doc, &Value::Null, &c).0, "≈71");
}
#[test]
fn phase_overrides_stale_nested_state() {
    let mut frame = Capsule::default();
    let words = json!({"reelAlert":"danger","reelDone":"done","liveHooked":"hook","livePatrolShore":"shore","liveLocked":"lock","goldShadow":"gold"});
    let mut v = json!({"category":"fishing","phase":"reeling","fishing":{"patrol":{},"fish_shadow":{"state":"locked","is_gold":true,"x":3,"y":5},"reel":{"line_state":"red_danger"}}});
    live::apply(&mut frame, &v, &words);
    assert!(frame.danger);
    v["fishing"]["reel"]["line_state"] = json!("done");
    for (phase, badge) in [
        ("reeling", "done"),
        ("patrolling", "shore"),
        ("bite_detected", "hook"),
        ("aiming", "lock"),
    ] {
        v["phase"] = json!(phase);
        live::apply(&mut frame, &v, &words);
        assert_eq!(frame.status, badge);
        assert!(!frame.danger);
    }
    assert!(frame.detail.contains("(3,5)"));
    assert!(frame.detail.contains("gold"));
    v["category"] = json!("other");
    v["phase"] = json!("reeling");
    live::apply(&mut frame, &v, &words);
    assert_eq!(frame.status, "lock");
}
#[test]
fn service_day_and_unambiguous_legacy_owner() {
    let now = DateTime::parse_from_rfc3339("2026-12-20T05:59:59+08:00")
        .unwrap()
        .to_utc();
    assert_eq!(game_day(now, None), "2026-12-19");
    assert_eq!(game_day(now + Duration::seconds(1), None), "2026-12-20");
    let mut ledger = json!({"sessions":[{"status":"running"}]});
    assert!(owned_task(&ledger, "abc", None).is_some());
    ledger["sessions"]
        .as_array_mut()
        .unwrap()
        .push(json!({"status":"running"}));
    assert!(owned_task(&ledger, "abc", None).is_none());
}

#[test]
fn unowned_run_cannot_read_today_or_analysis() {
    for tab in 0..4 {
        let frame = view(
            Selection {
                today: true,
                tab,
                ..Default::default()
            },
            "unknown",
        );
        assert_eq!(frame["values"][0], "0条");
        assert!(!frame["analysis"].to_string().contains("0.3.1"));
        assert!(frame["trend"].as_array().unwrap().is_empty());
    }
}
#[test]
fn last_catch_uses_game_clock_and_localized_alias() {
    let mut doc = fixture();
    doc["stats"]["days"]["2026-12-20"]["sessions"][3]["last_catch"] =
        json!({"name":"ocr","time":"2026-12-20T02:45:00Z","radiant":true});
    let frame = project(
        &doc,
        &json!({"aliases":{"ocr":"fish"},"prices":{"fish":{"name":"Bass"}},"words":{"liveLastCatch":"{{name}} {{time}}"}}),
        Selection::default(),
        Some("run3"),
        false,
        "2026-12-20T04:00:00Z".parse().unwrap(),
    );
    assert!(frame["detail"].as_str().unwrap().starts_with("Bass 10:45"));
    assert_eq!(frame["catchNotice"]["label"], "Bass");
}
#[test]
fn missing_timestamp_never_creates_an_eight_am_bucket() {
    assert!(hourly(&json!({"duration_secs":300,"catches":1}), false, 8).is_empty());
    assert_eq!(
        hourly(
            &json!({"started_at":"2026-12-20T03:00:00Z","catches":1}),
            false, 8
        ),
        vec![[11., 0., 0., 1., 0.]]
    );
}

fn beach_fixture() -> Value {
    let sessions: Vec<_> = (0..4)
        .map(|i| {
            json!({
                "kind": "shore",
                "mode": "beachcombing",
                "session_id": format!("shore-000000000{i}"),
                "meta": {
                    "obsyc_run_id": format!("brun{i}"),
                    "patrol_direction": if i < 2 { "ccw" } else { "cw" },
                    "confidence_percent": if i < 2 { 25 } else { 30 },
                    "target_mode": "all",
                    "attempts": if i < 2 { 10 } else { 15 },
                    "unconfirmed": 1,
                    "max_catches": 20
                },
                "started_at": format!("2026-12-21T1{i}:00:00+08:00"),
                "duration_secs": 600,
                "app_version": if i < 2 { "0.3.0-beta.2" } else { "0.3.0-beta.3" },
                "catches": if i < 2 { 8 } else { 12 },
                "species": { "椰子螺": if i < 2 { 2 } else { 4 }, "海胆": 6 },
                "species_rarity": { "椰子螺": "gold" },
                "radiant_species": { "椰子螺": 1 },
                "last_catch": { "name": "椰子螺", "time": "2026-12-21T13:05:00+08:00", "rarity": "gold", "radiant": true },
                "status": "completed",
                "hourly": { "13": { "active_secs": 600, "catches": if i < 2 { 8 } else { 12 } } }
            })
        })
        .collect();
    json!({
        "stats": {
            "kinds": {
                "shore": {
                    "days": {
                        "2026-12-21": {
                            "sessions": sessions,
                            "summary": { "sessions": 4, "catches": 40, "duration_secs": 2400 },
                            "species": { "椰子螺": 12, "海胆": 24 },
                            "species_rarity": { "椰子螺": "gold" },
                            "radiant_species": { "椰子螺": 4 }
                        }
                    }
                }
            }
        }
    })
}

fn beach_config() -> Value {
    json!({
        "scene": "beachcombing",
        "theme": "dark",
        "more": "更多",
        "unpriced": "—",
        "weights": [0.5, 0.3, 0.2],
        "sellRadiant": false,
        "shorePrices": {
            "椰子螺": { "name": "椰子螺", "prices": [100, 150, 200], "rarity": "gold", "book": 100 },
            "海胆": { "name": "海胆", "prices": [20, 30, 40], "rarity": "normal", "book": 20 }
        },
        "words": {
            "perHour": "/时",
            "beachCountUnit": "只",
            "beachCaughtLabel": "已赶海数",
            "actualEfficiency": "实际效率",
            "estimatedEfficiency": "预估效率",
            "estimatedIncome": "预计收益"
        }
    })
}

#[test]
fn beachcombing_projection_covers_kpis_prices_trend_and_all_analysis_tabs() {
    let now = DateTime::parse_from_rfc3339("2026-12-21T13:10:00+08:00")
        .unwrap()
        .to_utc();
    let doc = beach_fixture();
    let cfg = beach_config();

    let tab0 = project_beachcombing(&doc, &cfg, Selection::default(), Some("brun3"), true, now);
    let c: Capsule = serde_json::from_value(tab0.clone()).unwrap();
    assert_eq!(c.scene, "beachcombing");
    assert_eq!(c.labels[0], "已赶海数");
    assert_eq!(c.values[0], "12只");
    assert_eq!(c.values[1], "72.0/时");
    assert!(c.values[3].starts_with('≈'));
    assert_eq!(tab0["trend"][0][3], 12.0);
    assert_eq!(tab0["trend"][0][4], 1.0);
    assert_eq!(tab0["catchNotice"]["label"], "椰子螺");
    assert_eq!(tab0["catchNotice"]["radiant"], true);
    assert_eq!(tab0["catchNotice"]["rarity"], "gold");
    assert_eq!(tab0["countUnit"], "只");
    assert_eq!(tab0["speciesPanel"]["latest_icon_key"], "椰子螺");
    assert!(tab0["speciesPanel"]["gold_total"].is_u64());
    assert!(tab0["speciesPanel"]["purple_total"].is_u64());
    assert!(tab0["speciesPanel"]["items"][0]["icon_key"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));
    assert!(!tab0.to_string().contains("brun3"));

    let today = project_beachcombing(
        &doc,
        &cfg,
        Selection {
            today: true,
            ..Default::default()
        },
        Some("brun3"),
        true,
        now,
    );
    assert_eq!(today["values"][0], "40只");

    let tab1 = project_beachcombing(
        &doc,
        &cfg,
        Selection {
            tab: 1,
            ..Default::default()
        },
        Some("brun3"),
        true,
        now,
    );
    assert_eq!(tab1["analysis"]["history"]["count"], 4);
    assert_eq!(tab1["analysis"]["history"]["unit"], "只/时");
    assert_eq!(tab1["analysis"]["history"]["modes"], json!(["全部", "自动", "常驻"]));
    assert_eq!(tab1["analysis"]["pair"][0]["catches"], 12.0);
    let mut cmp = crate::comparison::Cache::default();
    let metrics = cmp.project_for(&tab1["analysis"]["pair"], true).unwrap();
    assert_eq!(metrics[1].label, "捕获率");
    assert_eq!(metrics[4].label, "出金率");
    assert_eq!(metrics[5].label, "出紫率");
    assert_eq!(metrics[6].label, "收获数");
    assert!(metrics[6].values[0].ends_with('只'));

    let tab2 = project_beachcombing(
        &doc,
        &cfg,
        Selection {
            tab: 2,
            ..Default::default()
        },
        Some("brun3"),
        true,
        now,
    );
    assert_eq!(tab2["analysis"]["versions"][0]["title"], "v0.3.0-beta.3");
    let mut versions = crate::comparison::Versions::default();
    let vlist = versions
        .visible_for(&tab2["analysis"]["versions"], &mut 0, true, vec!["全部".into(), "自动".into(), "常驻".into()])
        .unwrap();
    assert!(vlist.cards[0].summary.contains('只'));
    assert!(vlist.cards[0].detail.contains("捕获率"));

    let tab3 = project_beachcombing(
        &doc,
        &cfg,
        Selection {
            tab: 3,
            ..Default::default()
        },
        Some("brun3"),
        true,
        now,
    );
    let sp = crate::strategy::recommend(&tab3["analysis"]["strategy"], &mut 0).unwrap();
    assert_eq!(sp.goal_labels, ["效率", "捕获率"]);
    assert!(sp.header[0].contains("赶海搭配推荐"));
    assert!(sp.header[2].contains("顺时针"));
}

#[test]
fn beachcombing_live_telemetry_handles_claw_warning_and_isolates_from_fishing() {
    let mut frame = Capsule {
        scene: "beachcombing".into(),
        ..Default::default()
    };
    let words = json!({
        "beachCountUnit": "只",
        "beachLiveClawWarn": "龙虾举钳",
        "beachWaitClawLower": "等待放钳",
        "beachTargetClawedLobster": "螯龙虾",
        "beachLiveCaught": "已捕获",
        "beachCaughtWord": "捕获"
    });
    // Fishing packets must never mutate beachcombing frames.
    live::apply(
        &mut frame,
        &json!({"category":"fishing","phase":"reeling","fishing":{"reel":{"line_state":"red_danger"}}}),
        &words,
    );
    assert!(!frame.danger);
    assert!(frame.status.is_empty());

    // Lobster claw warning triggers danger alert.
    live::apply(
        &mut frame,
        &json!({
            "category": "beachcombing",
            "mode": "beachcombing",
            "phase": "claw_warning",
            "timer": {"elapsed_s": 2.4, "timeout_s": 8.0},
            "beachcombing": {
                "catches": 4,
                "max_catches": 20,
                "target": {"kind": "clawed_lobster", "x": 640, "y": 320, "dist_px": 120, "claw_warning": true}
            }
        }),
        &words,
    );
    assert!(frame.danger);
    assert_eq!(frame.status, "龙虾举钳");
    assert!(frame.detail.contains("螯龙虾"));
    assert!(frame.detail.contains("2.4s"));

    // Caught clears danger and shows quota progress.
    live::apply(
        &mut frame,
        &json!({
            "category": "beachcombing",
            "mode": "beachcombing",
            "phase": "caught",
            "beachcombing": {
                "catches": 5,
                "max_catches": 20,
                "clamp": {"last_species": "椰子螺"}
            }
        }),
        &words,
    );
    assert!(!frame.danger);
    assert_eq!(frame.status, "已捕获");
    assert!(frame.detail.contains("椰子螺"));
    assert!(frame.detail.contains("5/20只"));
}

#[test]
fn species_panel_splits_radiant_and_computes_rarity_counts_for_fish_and_beachcombing() {
    let now = DateTime::parse_from_rfc3339("2026-12-21T13:10:00+08:00")
        .unwrap()
        .to_utc();

    // Beachcombing: 椰子螺 total=4 with radiant=1 (gold) -> radiant=1, gold=3; 海胆 normal=6
    let bdoc = beach_fixture();
    let bcfg = beach_config();
    let btab = project_beachcombing(&bdoc, &bcfg, Selection::default(), Some("brun3"), true, now);
    let bsp = &btab["speciesPanel"];
    assert_eq!(bsp["counts"], json!([1, 3, 0, 6]));
    assert_eq!(bsp["latest_name"], "椰子螺");
    assert_eq!(bsp["latest_radiant"], true);
    assert!(bsp["summary"].as_str().unwrap().contains("捕获率"));
    let bitems = bsp["items"].as_array().unwrap();
    assert_eq!(bitems.len(), 3);
    assert_eq!(bitems[0]["name"], "椰子螺");
    assert_eq!(bitems[0]["radiant"], true);
    assert_eq!(bitems[0]["count"], 1);
    assert_eq!(bitems[1]["name"], "椰子螺");
    assert_eq!(bitems[1]["radiant"], false);
    assert_eq!(bitems[1]["count"], 3);
    assert_eq!(bitems[2]["name"], "海胆");
    assert_eq!(bitems[2]["count"], 6);

    // Fishing: 黄金锦鲤 total=3 radiant=1 (gold) -> radiant=1, gold=2; 红鲷鱼 purple=4; 鲫鱼 normal=5
    let mut fdoc = fixture();
    fdoc["stats"]["days"]["2026-12-20"]["sessions"][3]["fish"] =
        json!({"黄金锦鲤": 3, "红鲷鱼": 4, "鲫鱼": 5});
    fdoc["stats"]["days"]["2026-12-20"]["sessions"][3]["fish_rarity"] =
        json!({"黄金锦鲤": "gold", "红鲷鱼": "purple", "鲫鱼": "normal"});
    fdoc["stats"]["days"]["2026-12-20"]["sessions"][3]["radiant_fish"] = json!({"黄金锦鲤": 1});
    fdoc["stats"]["days"]["2026-12-20"]["sessions"][3]["last_catch"] = json!({
        "name": "黄金锦鲤",
        "time": "2026-12-20T05:05:00Z",
        "rarity": "gold",
        "radiant": true
    });
    let fcfg = json!({
        "theme": "dark",
        "more": "更多",
        "unpriced": "—",
        "weights": [0.5, 0.3, 0.2],
        "sellRadiant": false,
        "prices": {
            "黄金锦鲤": {"name": "黄金锦鲤", "prices": [300, 400, 500], "rarity": "gold"},
            "红鲷鱼": {"name": "红鲷鱼", "prices": [100, 150, 200], "rarity": "purple"},
            "鲫鱼": {"name": "鲫鱼", "prices": [20, 30, 40], "rarity": "normal"}
        },
        "words": {"countUnit": "条", "perHour": "/时"}
    });
    let fnow = DateTime::parse_from_rfc3339("2026-12-20T13:10:00+08:00")
        .unwrap()
        .to_utc();
    let ftab = project(&fdoc, &fcfg, Selection::default(), Some("run3"), true, fnow);
    let fsp = &ftab["speciesPanel"];
    assert_eq!(fsp["counts"], json!([1, 2, 4, 5]));
    assert_eq!(fsp["latest_name"], "黄金锦鲤");
    assert_eq!(fsp["latest_radiant"], true);
    assert!(fsp["summary"].as_str().unwrap().contains("上鱼率"));
    let fitems = fsp["items"].as_array().unwrap();
    assert_eq!(fitems.len(), 4);
    assert_eq!(fitems[0]["name"], "黄金锦鲤");
    assert_eq!(fitems[0]["radiant"], true);
    assert_eq!(fitems[0]["count"], 1);
    assert_eq!(fitems[1]["name"], "黄金锦鲤");
    assert_eq!(fitems[1]["radiant"], false);
    assert_eq!(fitems[1]["count"], 2);
}

#[test]
fn selection_change_for_clamps_out_of_range_mode_and_empty_unit_is_preserved() {
    let mut sel = Selection {
        tab: 1,
        mode: 4,
        ..Default::default()
    };
    sel.change_for(4, 3);
    assert_eq!(sel.mode, 0);
    sel.change_for(4, 3);
    assert_eq!(sel.mode, 1);

    let now = DateTime::parse_from_rfc3339("2026-12-21T13:10:00+08:00")
        .unwrap()
        .to_utc();
    let bdoc = beach_fixture();
    let mut bcfg = beach_config();
    bcfg["words"] = json!({"beachCountUnit": ""});
    let btab = project_beachcombing(&bdoc, &bcfg, Selection::default(), Some("brun3"), true, now);
    assert!(!btab["values"][0].as_str().unwrap().contains('只'));

    let mut cap = crate::Capsule {
        scene: "beachcombing".into(),
        ..Default::default()
    };
    let pkt = json!({
        "category": "beachcombing",
        "phase": "patrolling",
        "beachcombing": {"catches": 2, "max_catches": 10, "attempts": 3}
    });
    live::apply(&mut cap, &pkt, &bcfg["words"]);
    assert!(!cap.detail.contains('只'));
}

#[test]
fn species_panel_hardening_covers_today_fallback_book_prices_i18n_and_missing_attempts() {
    let now = DateTime::parse_from_rfc3339("2026-12-20T13:10:00+08:00")
        .unwrap()
        .to_utc();
    // 1. Today mode falls back to latest session last_catch, supports book flat-price,
    // hides ≈0 for unsold radiant-only catches, omits bogus 100.0% rate when meta.attempts is 0,
    // and respects non-zh-CN localized words.
    let bdoc = json!({
        "stats": {
            "kinds": {
                "shore": {
                    "days": {
                        "2026-12-20": {
                            "summary": {"catches": 3, "duration_secs": 300},
                            "species": {"神秘贝": 2, "波士顿龙虾": 1},
                            "radiant_species": {"波士顿龙虾": 1},
                            "species_rarity": {"神秘贝": "normal", "波士顿龙虾": "gold"},
                            "sessions": [{
                                "started_at": "2026-12-20T05:00:00Z",
                                "catches": 3,
                                "duration_seconds": 300,
                                "species": {"神秘贝": 2, "波士顿龙虾": 1},
                                "radiant_species": {"波士顿龙虾": 1},
                                "species_rarity": {"神秘贝": "normal", "波士顿龙虾": "gold"},
                                "last_catch": {
                                    "name": "波士顿龙虾",
                                    "time": "2026-12-20T05:04:00Z",
                                    "rarity": "gold",
                                    "radiant": true
                                },
                                "meta": {"obsyc_run_id": "run-shore", "mode": "assist"}
                            }]
                        }
                    }
                }
            }
        }
    });
    let cfg = json!({
        "lang": "en-US",
        "theme": "dark",
        "more": "More",
        "unpriced": "—",
        "weights": [0.5, 0.3, 0.2],
        "sellRadiant": false,
        "shorePrices": {
            "神秘贝": {"name": "Mystery Shell", "book": 50.0, "rarity": "normal"},
            "波士顿龙虾": {"name": "Boston Lobster", "prices": [200, 300, 400], "rarity": "gold"}
        },
        "words": {
            "beachCountUnit": "",
            "perHour": "/h",
            "beachSpeciesMeta": "{{kinds}} kinds · {{total}} caught",
            "filterAll": "All",
            "filterRadiant": "Radiant {{count}}",
            "filterGold": "Gold {{count}}",
            "filterPurple": "Purple {{count}}",
            "latest": "Latest",
            "beachMissSummary": "Capture rate {{rate}} · unconfirmed {{unconfirmed}}"
        }
    });
    let out = project_beachcombing(
        &bdoc,
        &cfg,
        Selection {
            today: true,
            ..Default::default()
        },
        Some("run-shore"),
        false,
        now,
    );
    let sp = &out["speciesPanel"];
    assert_eq!(sp["latest_name"], "Boston Lobster");
    assert_eq!(sp["latest_badge"], "Latest");
    assert_eq!(sp["meta"], "2 kinds · 3 caught");
    assert_eq!(sp["filters"], json!(["All", "Radiant 1", "Gold 0", "Purple 0"]));
    assert_eq!(sp["summary"], "Capture rate — · unconfirmed 0");
    assert_eq!(out["values"][0], "3");
    // Book flat price (2 * 50 = 100) is priced even without prices[2] array,
    // and unsold radiant-only lobster does not render "≈0" in legacy rows.
    assert_eq!(out["values"][3], "≈100");
    let legacy_rows = out["tabs"][0]["rows"].as_array().unwrap();
    assert!(!legacy_rows
        .iter()
        .any(|r| r.as_str().unwrap_or_default().contains("≈0")));
}

#[test]
fn session_mode_does_not_leak_prior_last_catch_and_today_capture_rate_aligns_numerator() {
    let now = DateTime::parse_from_rfc3339("2026-12-20T13:10:00+08:00")
        .unwrap()
        .to_utc();

    // 1. In session mode (today == false), a fresh session with 0 catches must NOT
    // fall back to an earlier session's last_catch.
    let mixed_shore = json!({
        "stats": {
            "kinds": {
                "shore": {
                    "days": {
                        "2026-12-20": {
                            "summary": {"catches": 16, "duration_secs": 900},
                            "species": {"海胆": 16},
                            "sessions": [
                                {
                                    "started_at": "2026-12-20T04:00:00Z",
                                    "catches": 10,
                                    "duration_seconds": 300,
                                    "species": {"海胆": 10},
                                    "last_catch": {"name": "海胆", "time": "2026-12-20T04:04:00Z", "rarity": "normal"},
                                    "meta": {"obsyc_run_id": "run-resident", "mode": "assist", "attempts": 0}
                                },
                                {
                                    "started_at": "2026-12-20T04:30:00Z",
                                    "catches": 6,
                                    "duration_seconds": 300,
                                    "species": {"海胆": 6},
                                    "last_catch": {"name": "海胆", "time": "2026-12-20T04:34:00Z", "rarity": "normal"},
                                    "meta": {"obsyc_run_id": "run-auto", "mode": "beachcombing", "attempts": 10, "unconfirmed": 2}
                                },
                                {
                                    "started_at": "2026-12-20T05:00:00Z",
                                    "catches": 0,
                                    "duration_seconds": 15,
                                    "species": {},
                                    "meta": {"obsyc_run_id": "run-fresh", "mode": "beachcombing", "attempts": 0}
                                }
                            ]
                        }
                    }
                }
            }
        }
    });
    let bcfg = beach_config();
    let fresh = project_beachcombing(
        &mixed_shore,
        &bcfg,
        Selection {
            today: false,
            ..Default::default()
        },
        Some("run-fresh"),
        false,
        now,
    );
    assert_eq!(fresh["speciesPanel"]["latest_name"], "");

    // 2. In today mode mixing resident (attempts=0, catches=10) and auto (attempts=10, catches=6),
    // capture_rate numerator must count only attempts>0 sessions: 6 / 10 = 60.0% (not 100.0%).
    let today_out = project_beachcombing(
        &mixed_shore,
        &bcfg,
        Selection {
            today: true,
            ..Default::default()
        },
        Some("run-auto"),
        false,
        now,
    );
    assert_eq!(today_out["speciesPanel"]["summary"], "捕获率 60.0% · 未确认 2");

    // 3. Same session-mode guard for fishing: fresh session with no last_catch stays empty.
    let mut fdoc = fixture();
    fdoc["stats"]["days"]["2026-12-20"]["sessions"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "mode": "inland_lake",
            "session_id": "fresh",
            "meta": {"obsyc_run_id": "run-fresh-fish"},
            "started_at": "2026-12-20T05:09:00Z",
            "duration_secs": 10,
            "casts": 0,
            "catches": 0,
            "fish": {},
            "status": "running"
        }));
    let fcfg = json!({
        "theme": "dark",
        "more": "更多",
        "unpriced": "—",
        "weights": [0.5, 0.3, 0.2],
        "prices": {},
        "words": {"countUnit": "条", "perHour": "/时"}
    });
    let fresh_fish = project(
        &fdoc,
        &fcfg,
        Selection {
            today: false,
            ..Default::default()
        },
        Some("run-fresh-fish"),
        false,
        now,
    );
    assert_eq!(fresh_fish["speciesPanel"]["latest_name"], "");
}

#[test]
fn server_reset_and_hourly_buckets_agree() {
    let reset = DateTime::parse_from_rfc3339("2026-12-20T11:00:00Z").unwrap().to_utc();
    assert_eq!(game_day(reset - Duration::seconds(1), Some("us")), "2026-12-19");
    assert_eq!(game_day(reset, Some("us")), "2026-12-20");
    let row = json!({"started_at":reset.to_rfc3339(),"catches":1});
    assert_eq!(hourly(&row, false, -5)[0][0], 6.);
    assert_eq!(hourly(&row, false, 1)[0][0], 12.);
}
