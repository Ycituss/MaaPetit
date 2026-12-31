//! Map a single current phase. Python merges nested fields across phases.
use super::{n, s, tr};
use crate::Capsule;
use serde_json::Value;

fn label(v: &Value, field: &str, key: &str, fallback: &str) -> String {
    let mapped = tr(v, key);
    if mapped.is_empty() {
        if field.is_empty() {
            tr(v, fallback).into()
        } else {
            field.into()
        }
    } else {
        mapped.into()
    }
}

pub fn apply(f: &mut Capsule, t: &Value, w: &Value) {
    if !t.is_object() {
        return;
    }
    if f.scene == "beachcombing" {
        if s(t, "category") == "beachcombing" || s(t, "mode") == "beachcombing" {
            apply_beachcombing(f, t, w);
        }
        return;
    }
    if !matches!(s(t, "category"), "" | "fishing") {
        return;
    }
    let l = |key: &str| tr(w, key);
    let count =
        |k: &str, v: &Value| l(k).replace("{{count}}", &v.as_u64().unwrap_or(0).to_string());
    let mode = label(
        w,
        s(t, "mode"),
        &format!("mode.{}", s(t, "mode")),
        "modeGeneric",
    );
    let fish = &t["fishing"];
    let r = &fish["reel"];
    let b = &fish["bite"];
    let sh = &fish["fish_shadow"];
    let p = &fish["patrol"];
    let timer = &t["timer"];
    let elapsed = n(timer, "elapsed_s");
    let limit = n(timer, "timeout_s");
    let progress = |fallback: f64| {
        if !timer["elapsed_s"].is_number() {
            fallback
        } else if limit > 0. {
            elapsed / limit
        } else {
            0.
        }
    };
    let mut meta = if n(fish, "cast_no") > 0. {
        l("castOrdinal").replace("{{n}}", &fish["cast_no"].to_string())
    } else {
        mode.clone()
    };
    let phase = s(t, "phase");
    let detail = s(t, "detail");
    let fallback = |other: String| {
        if detail.is_empty() {
            other
        } else {
            detail.into()
        }
    };
    let state = s(sh, "state");
    let shadow = || label(w, state, &format!("shadow.{state}"), "shadowIdle");
    let outcome = |code: &str| label(w, code, &format!("outcome.{code}"), "reelDone");
    let green = 0x34d399;
    let yellow = 0xfbbf24;
    let blue = 0x38bdf8;
    f.danger = false;
    let (badge, text, color, pct) = match phase {
        "reeling" if s(r, "line_state") == "done" => {
            let mut code = s(r, "outcome");
            if code.is_empty() {
                code = s(t, "outcome")
            }
            let caught = matches!(code, "caught" | "new_catch");
            let text = l("liveOutcomeRed")
                .replace("{{outcome}}", &outcome(code))
                .replace("{{red}}", &count("redPauses", &r["red_pauses"]));
            (
                l(if caught { "outcomeCaught" } else { "reelDone" }),
                fallback(text),
                if caught { green } else { yellow },
                if caught { 1. } else { 0. },
            )
        }
        "reeling" => {
            let down = r["lmb_down"] == true;
            let line = s(r, "line_state");
            f.danger = line == "red_danger";
            let warn = matches!(line, "red_clearing" | "hdr_heartbeat");
            let key = match line {
                "red_danger" if down => "reelRedPulse",
                "red_danger" => "reelRedRelease",
                "red_clearing" => "reelRedClearing",
                "hdr_heartbeat" => "reelHdr",
                "initial_lift" => "reelLiftGuard",
                "safe_pull" => "reelSafePull",
                "tab_confirm" => "reelTabConfirm",
                _ => "reelSafe",
            };
            let mut parts = vec![l(key).to_owned()];
            if r.is_object() {
                parts.push(l(if down { "reelHold" } else { "reelRelease" }).into())
            }
            parts.push(count("redPauses", &r["red_pauses"]));
            if r["line_locked"] == true {
                parts.push(l("lineLocked").into())
            }
            if r["hdr_guard"] == true {
                parts.push("HDR".into())
            }
            if timer["elapsed_s"].is_number() {
                meta = format!(
                    "{elapsed:.1}s/{}",
                    if limit > 0. {
                        format!("{limit:.0}s")
                    } else {
                        "--".into()
                    }
                )
            }
            let ratio = if r["elapsed_s"].is_number() && n(r, "timeout_s") > 0. {
                n(r, "elapsed_s") / n(r, "timeout_s")
            } else {
                progress(0.64)
            };
            (
                l(if f.danger {
                    "reelAlert"
                } else if warn {
                    "reelBuffer"
                } else {
                    "reelSafe"
                }),
                parts.join(" · "),
                if f.danger {
                    0xfb7185
                } else if warn {
                    yellow
                } else {
                    green
                },
                ratio,
            )
        }
        "bite_detected" | "waiting_bite" | "casting" => {
            let hit = phase == "bite_detected" || b["hit"] == true;
            let e = b["elapsed_s"].as_f64().unwrap_or(elapsed);
            let end = b["timeout_s"]
                .as_f64()
                .or(timer["timeout_s"].as_f64())
                .unwrap_or(25.);
            let message = if hit {
                let score = if phase == "bite_detected" && !b["cc_score"].is_number() {
                    l("liveHookLift").into()
                } else {
                    l("liveHookLiftScore").replace("{{score}}", &format!("{:.2}", n(b, "cc_score")))
                };
                if phase == "bite_detected" {
                    fallback(score)
                } else {
                    score
                }
            } else if b.is_object() {
                let mut a = format!(
                    "{} · {e:.1}s / {end}s",
                    l(if b["fish_present"] == false {
                        "biteAway"
                    } else {
                        "biteWatch"
                    })
                );
                for (field, key) in [("tab_streak", "tabStreak"), ("miss_streak", "missStreak")] {
                    if n(b, field) > 0. {
                        a.push_str(" · ");
                        a.push_str(&count(key, &b[field]));
                        break;
                    }
                }
                a
            } else {
                fallback(l("liveSplash").into())
            };
            (
                l(if hit {
                    "liveHooked"
                } else if phase == "casting" {
                    "liveCasting"
                } else {
                    "liveWaitingBite"
                }),
                message,
                if hit { green } else { 0x22d3ee },
                if hit {
                    1.
                } else if end > 0. {
                    e / end
                } else {
                    0.45
                },
            )
        }
        "bite_timeout" | "retreating" | "stall_recovery" | "lost_coast" | "pier_bypass" => {
            let badge = match phase {
                "bite_timeout" => "liveBiteTimeout",
                "stall_recovery" => "liveUnstuck",
                "lost_coast" => "liveFindCoast",
                "pier_bypass" => "liveBypassPier",
                _ => "liveRecover",
            };
            let text = if phase == "stall_recovery" && !s(p, "recovery").is_empty() {
                l("liveUnstuckDetail").replace("{{detail}}", s(p, "recovery"))
            } else if matches!(phase, "retreating" | "bite_timeout")
                && !s(sh, "retreat_reason").is_empty()
            {
                let mut a = l("liveRetreatDetail").replace("{{reason}}", s(sh, "retreat_reason"));
                if n(sh, "cooldown_s") > 0. {
                    a.push_str(&format!(" ({}s)", n(sh, "cooldown_s")))
                }
                a
            } else {
                fallback(shadow())
            };
            if n(p, "stall_streak") > 0. {
                meta = count("stallStep", &p["stall_streak"])
            }
            (l(badge), text, yellow, progress(0.5))
        }
        "aiming" | "fish_spotted" | "verifying_fish" => {
            let mut parts = vec![shadow()];
            if sh["is_gold"] == true {
                meta = l("goldShadow").into();
                parts.push(meta.clone())
            }
            if sh["x"].is_number() && sh["y"].is_number() {
                parts.push(format!("({},{})", sh["x"], sh["y"]));
                if n(sh, "dist_px") > 0. {
                    parts.push(format!("{:.0}px", n(sh, "dist_px")))
                }
            }
            if !s(sh, "reticle_state").is_empty() {
                parts.push(l("reticle").replace("{{state}}", s(sh, "reticle_state")))
            }
            (
                l(if state == "locked" {
                    "liveLocked"
                } else if phase == "fish_spotted" {
                    "shadowSpotted"
                } else if phase == "verifying_fish" {
                    "liveVerify"
                } else {
                    "liveAimLoop"
                }),
                parts.join(" · "),
                0xa78bfa,
                if state == "locked" {
                    0.9
                } else {
                    progress(0.58)
                },
            )
        }
        "patrol" | "patrolling" => {
            meta = mode;
            let text = if p.is_object() {
                let side = l(match s(p, "ocean_side") {
                    "left" => "oceanLeft",
                    "right" => "oceanRight",
                    _ => "liveAlongShore",
                });
                let mut parts = vec![l("livePatrolMove").replace("{{side}}", side).replace(
                    "{{speed}}",
                    l(if p["sprinting"] == true {
                        "sprint"
                    } else {
                        "walk"
                    }),
                )];
                if p["ocean_ratio"].is_number() {
                    parts.push(
                        l("ocean")
                            .replace("{{pct}}", &format!("{:.0}", 100. * n(p, "ocean_ratio"))),
                    )
                }
                parts.push(count("stallTicks", &p["stall_ticks"]));
                parts.join(" · ")
            } else {
                fallback(l("shadowSearching").into())
            };
            (
                l(if p.is_object() {
                    "livePatrolShore"
                } else {
                    "livePatrolSeek"
                }),
                text,
                blue,
                progress(0.35),
            )
        }
        _ => {
            let running = t["running"] == true;
            let badge = if !s(t, "phase_label").is_empty() {
                s(t, "phase_label")
            } else if !phase.is_empty() {
                phase
            } else {
                l(if running { "liveRunning" } else { "liveEnded" })
            };
            let text = if !running && !s(t, "outcome").is_empty() {
                l("liveModeOutcome")
                    .replace("{{mode}}", &mode)
                    .replace("{{outcome}}", &outcome(s(t, "outcome")))
            } else {
                mode
            };
            (
                badge,
                fallback(text),
                if running { blue } else { 0x94a3b8 },
                progress(if running { 0.45 } else { 0. }),
            )
        }
    };
    f.status = badge.into();
    f.detail = format!("{text}  {meta}").trim().into();
    f.accent = color;
    f.progress = pct.clamp(0., 1.) as f32;
}

fn word<'a>(w: &'a Value, key: &str, fallback: &'a str) -> &'a str {
    let v = tr(w, key);
    if v.is_empty() {
        fallback
    } else {
        v
    }
}

fn word_allow_empty<'a>(w: &'a Value, key: &str, fallback: &'a str) -> &'a str {
    w.get(key).and_then(Value::as_str).unwrap_or(fallback)
}

fn apply_beachcombing(f: &mut Capsule, t: &Value, w: &Value) {
    let bc = &t["beachcombing"];
    let target = &bc["target"];
    let patrol = &bc["patrol"];
    let clamp = &bc["clamp"];
    let timer = &t["timer"];
    let elapsed = n(timer, "elapsed_s");
    let limit = n(timer, "timeout_s");
    let catches = n(bc, "catches") as u64;
    let max_catches = n(bc, "max_catches") as u64;
    let attempts = n(bc, "attempts") as u64;
    let unit = word_allow_empty(w, "beachCountUnit", "只");
    let mode = word(w, "beachModeAuto", "海岸赶海");
    let mut meta = if max_catches > 0 {
        format!("{catches}/{max_catches}{unit}")
    } else if attempts > 0 {
        word(w, "beachClampOrdinal", "第 {{n}} 钳").replace("{{n}}", &attempts.to_string())
    } else {
        mode.to_owned()
    };
    let phase = s(t, "phase");
    let detail = s(t, "detail");
    let fallback = |other: String| {
        if detail.is_empty() {
            other
        } else {
            detail.into()
        }
    };
    let target_kind = s(target, "kind");
    let target_label = match target_kind {
        "shrimp" => word(w, "beachTargetShrimp", "虾"),
        "crab" => word(w, "beachTargetCrab", "螃蟹"),
        "hermit_crab" => word(w, "beachTargetHermitCrab", "寄居蟹"),
        "urchin" => word(w, "beachTargetUrchin", "海胆"),
        "shell" => word(w, "beachTargetShell", "贝类"),
        "langoustine" => word(w, "beachTargetLangoustine", "海螯虾"),
        "clawed_lobster" => word(w, "beachTargetClawedLobster", "螯龙虾"),
        "spiny_lobster" => word(w, "beachTargetSpinyLobster", "龙虾"),
        _ => "",
    };
    let quota_ratio = if max_catches > 0 {
        (catches as f64 / max_catches as f64).clamp(0.08, 1.0)
    } else {
        0.35
    };
    let green = 0x34d399;
    let yellow = 0xfbbf24;
    let teal = 0x2dd4bf;
    let blue = 0x38bdf8;
    let purple = 0xa78bfa;
    let rose = 0xfb7185;
    let claw_warn = phase == "claw_warning"
        || (matches!(phase, "chasing" | "target_spotted") && target["claw_warning"] == true);
    f.danger = claw_warn;
    let (badge, text, color, pct) = if claw_warn {
        let mut parts = vec![];
        if !target_label.is_empty() {
            parts.push(target_label.to_owned());
        }
        parts.push(word(w, "beachWaitClawLower", "等待放钳").to_owned());
        if target["x"].is_number() && target["y"].is_number() {
            parts.push(format!("({},{})", target["x"], target["y"]));
            if n(target, "dist_px") > 0. {
                parts.push(format!("{:.0}px", n(target, "dist_px")));
            }
        }
        if timer["elapsed_s"].is_number() {
            meta = format!("{elapsed:.1}s");
        }
        let ratio = if timer["elapsed_s"].is_number() && limit > 0. {
            elapsed / limit
        } else {
            0.75
        };
        (
            word(w, "beachLiveClawWarn", "龙虾举钳"),
            parts.join(" · "),
            rose,
            ratio,
        )
    } else {
        match phase {
            "caught" => {
                let species = s(clamp, "last_species");
                let text = if !species.is_empty() {
                    format!("{}「{species}」", word(w, "beachCaughtWord", "捕获"))
                } else {
                    fallback(word(w, "beachLiveCaught", "已捕获").to_owned())
                };
                (
                    word(w, "beachLiveCaught", "已捕获"),
                    text,
                    green,
                    if max_catches > 0 { quota_ratio } else { 1.0 },
                )
            }
            "clamping" => {
                if attempts > 0 {
                    meta = word(w, "beachClampOrdinal", "第 {{n}} 钳")
                        .replace("{{n}}", &attempts.to_string());
                }
                let action = if clamp["held"] == true {
                    word(w, "beachClampRelease", "松键出钳")
                } else {
                    word(w, "beachClampTap", "点按出钳")
                };
                let text = if !target_label.is_empty() {
                    format!("{target_label} · {action}")
                } else {
                    fallback(action.to_owned())
                };
                (word(w, "beachLiveClamping", "出钳捕获"), text, 0x22d3ee, 0.92)
            }
            "chasing" | "target_spotted" => {
                let cautious = target["cautious"] == true || s(target, "move_mode") == "sneak";
                let mut parts = vec![];
                if !target_label.is_empty() {
                    parts.push(target_label.to_owned());
                }
                if target["x"].is_number() && target["y"].is_number() {
                    parts.push(format!("({},{})", target["x"], target["y"]));
                    if n(target, "dist_px") > 0. {
                        parts.push(format!("{:.0}px", n(target, "dist_px")));
                    }
                }
                if cautious && phase == "target_spotted" {
                    parts.push(word(w, "beachMoveSneak", "潜行接近").to_owned());
                }
                let badge = if phase == "target_spotted" {
                    word(w, "beachLiveSpotted", "发现目标")
                } else if cautious {
                    word(w, "beachLiveSneak", "潜行接近")
                } else {
                    word(w, "beachLiveChasing", "追捕目标")
                };
                (
                    badge,
                    if parts.is_empty() {
                        fallback(badge.to_owned())
                    } else {
                        parts.join(" · ")
                    },
                    purple,
                    0.62,
                )
            }
            "patrolling" => {
                let text = if patrol.is_object() {
                    let side = match s(patrol, "ocean_side") {
                        "left" => word(w, "oceanLeft", "左海"),
                        "right" => word(w, "oceanRight", "右海"),
                        _ => word(w, "liveAlongShore", "沿岸"),
                    };
                    let speed = if patrol["sprinting"] == true {
                        word(w, "sprint", "疾跑")
                    } else {
                        word(w, "walk", "步行")
                    };
                    let mut parts = vec![word(w, "livePatrolMove", "{{side}}{{speed}}")
                        .replace("{{side}}", side)
                        .replace("{{speed}}", speed)];
                    match s(patrol, "patrol_dir") {
                        "ccw" => parts.push(word(w, "beachDirCcw", "逆时针").to_owned()),
                        "cw" => parts.push(word(w, "beachDirCw", "顺时针").to_owned()),
                        _ => {}
                    }
                    if patrol["pier_bypass"] == true {
                        parts.push(word(w, "liveBypassPier", "绕过栈桥").to_owned());
                    } else if patrol["ocean_ratio"].is_number() {
                        parts.push(
                            word(w, "ocean", "海：{{pct}}%")
                                .replace("{{pct}}", &format!("{:.0}", 100. * n(patrol, "ocean_ratio"))),
                        );
                    }
                    parts.join(" · ")
                } else {
                    fallback(word(w, "beachPatrolSearching", "沿岸巡逻寻找赶海目标").to_owned())
                };
                (word(w, "livePatrolShore", "沿岸巡逻"), text, blue, quota_ratio)
            }
            "sweeping" => (
                word(w, "beachLiveSweeping", "周围复查"),
                fallback(word(w, "beachSweepDetail", "扫描周围浅滩与沙滩目标").to_owned()),
                teal,
                quota_ratio.max(0.45),
            ),
            "lost_coast" | "unstuck" | "reef_bypass" => {
                let badge = if phase == "lost_coast" {
                    word(w, "liveFindCoast", "重寻海岸")
                } else {
                    word(w, "liveUnstuck", "卡路脱困")
                };
                if n(patrol, "stall_streak") > 0. {
                    meta = word(w, "stallStep", "卡路阶：{{count}}")
                        .replace("{{count}}", &patrol["stall_streak"].to_string());
                }
                (badge, fallback(badge.to_owned()), yellow, 0.5)
            }
            "equip_tongs" => (
                word(w, "beachLiveEquip", "切换赶海钳"),
                fallback(word(w, "beachEquipDetail", "确认赶海钳已装备").to_owned()),
                blue,
                0.25,
            ),
            "eating" => (
                word(w, "beachLiveEating", "补充体力"),
                fallback(word(w, "beachEatingDetail", "检测到力气不足，准备进食").to_owned()),
                green,
                0.5,
            ),
            _ => {
                let running = t["running"] == true;
                let badge = if !s(t, "phase_label").is_empty() {
                    s(t, "phase_label")
                } else if !phase.is_empty() {
                    phase
                } else {
                    word(
                        w,
                        if running { "liveRunning" } else { "liveEnded" },
                        if running { "执行中" } else { "已结束" },
                    )
                };
                (
                    badge,
                    fallback(mode.to_owned()),
                    if running { teal } else { 0x94a3b8 },
                    if running { quota_ratio } else { 0.0 },
                )
            }
        }
    };
    f.status = badge.into();
    f.detail = format!("{text}  {meta}").trim().into();
    f.accent = color;
    f.progress = pct.clamp(0., 1.) as f32;
}
