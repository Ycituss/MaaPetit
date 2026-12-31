//! Serialize task evidence and route logs within the Sentry envelope budget.
use crate::task_diagnostics::{self, DiagnosticLogs};
use std::time::SystemTime;

/// Relay accepts at most 1 MiB for a logs envelope item, while sentry-rust batches
/// up to 100 records without considering their byte size. Keeping each locally
/// serialized record within 7 KiB leaves headroom for SDK-added attributes and the
/// JSON array framing of a full batch.
const MAX_SERIALIZED_DIAGNOSTIC_LOG_BYTES: usize = 7 * 1024;
const MAX_DIAGNOSTIC_LOG_ATTRIBUTE_CHARACTERS: usize = 200;

#[derive(Clone, Copy)]
pub(super) struct DiagnosticLogContext<'a> {
    pub(super) event_id: &'a str,
    pub(super) run_id: &'a str,
    pub(super) obsyc_task_id: i64,
    pub(super) task_name: &'a str,
    pub(super) failure_node: &'a str,
    pub(super) failure_stage: &'a str,
    pub(super) trace_id: Option<sentry::protocol::TraceId>,
    pub(super) span_id: Option<sentry::protocol::SpanId>,
}

pub(super) fn failure(logs: &DiagnosticLogs, context: DiagnosticLogContext<'_>) {
    for source in &logs.entries {
        for record in build_diagnostic_log_records(source, context) {
            sentry::Hub::current().capture_log(record);
        }
    }
}

pub(super) fn route(
    records: &[serde_json::Value],
    run_id: &str,
    obsyc_task_id: i64,
    task_name: &str,
    trace_id: Option<sentry::protocol::TraceId>,
    span_id: Option<sentry::protocol::SpanId>,
) {
    let timestamp = SystemTime::now();
    let task_label = if task_name.is_empty() {
        "unknown-task"
    } else {
        task_name
    };

    for record in records {
        let route_id = record
            .get("route")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown-route");
        let route_hash = record
            .get("route_hash")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let route_map = record
            .get("map")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let executor = record
            .get("executor")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let mode = record
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let outcome = record
            .get("outcome")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let route_success = record
            .get("success")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let mut base_attrs = sentry::protocol::Map::new();
        for (key, value) in [
            ("diagnostic.reason", "route_tuning"),
            ("diagnostic.kind", "route_telemetry"),
            ("run.id", run_id),
            ("task.name", task_label),
            ("route.id", route_id),
            ("route.hash", route_hash),
            ("route.map", route_map),
            ("route.executor", executor),
            ("route.mode", mode),
            ("route.outcome", outcome),
        ] {
            if !value.is_empty() {
                base_attrs.insert(key.to_string(), bounded_log_attribute(value).into());
            }
        }
        base_attrs.insert("task.id".to_string(), obsyc_task_id.into());
        base_attrs.insert("route.success".to_string(), route_success.into());
        for (field, attr_key) in [
            ("point_count", "route.point_count"),
            ("visited_count", "route.visited_count"),
            ("unstuck_total", "route.unstuck_total"),
            ("missed_actions", "route.missed_actions"),
            ("recovered_waypoints", "route.recovered_waypoints"),
            ("turnback_waypoints", "route.turnback_waypoints"),
            ("turnback_total", "route.turnback_total"),
            ("turnback_total_ms", "route.turnback_total_ms"),
            ("stationary_turns_total", "route.stationary_turns"),
            ("moving_turns_total", "route.moving_turns"),
            ("turn_stop_total_ms", "route.turn_stop_ms"),
            ("failed_index", "route.failed_index"),
        ] {
            if let Some(val) = record.get(field).and_then(|v| v.as_i64()) {
                base_attrs.insert(attr_key.to_string(), val.into());
            }
        }
        if let Some(tid) = trace_id {
            base_attrs.insert("trace.id".to_string(), tid.to_string().into());
        }
        if let Some(sid) = span_id {
            let sid_str = sid.to_string();
            base_attrs.insert("span.id".to_string(), sid_str.clone().into());
            base_attrs.insert("parent_span_id".to_string(), sid_str.into());
        }

        if let Ok(serialized) = serde_json::to_string(record) {
            let mut sizing_attrs = base_attrs.clone();
            sizing_attrs.insert("log.chunk_index".to_string(), u64::MAX.into());
            sizing_attrs.insert("log.chunk_count".to_string(), u64::MAX.into());
            let chunks = serialized_log_chunks(&serialized, &sizing_attrs, trace_id, timestamp);
            let chunk_count = chunks.len() as u64;
            let level = if outcome == "clean" {
                sentry::protocol::LogLevel::Info
            } else {
                sentry::protocol::LogLevel::Warn
            };
            for (idx, chunk) in chunks.into_iter().enumerate() {
                let mut attrs = base_attrs.clone();
                attrs.insert("log.chunk_index".to_string(), (idx as u64).into());
                attrs.insert("log.chunk_count".to_string(), chunk_count.into());
                sentry::Hub::current().capture_log(sentry::protocol::Log {
                    level,
                    body: chunk.to_string(),
                    trace_id,
                    timestamp,
                    severity_number: None,
                    attributes: attrs,
                });
            }
        }

        let Some(waypoints) = record.get("waypoints").and_then(|v| v.as_array()) else {
            continue;
        };
        for wp in waypoints {
            let wp_outcome = wp
                .get("outcome")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let wp_action = wp
                .get("action")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let wp_direction = wp
                .get("direction")
                .and_then(|v| v.as_str())
                .unwrap_or("UNKNOWN");
            let wp_next_outcome = wp
                .get("next_outcome")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let mut wp_attrs = sentry::protocol::Map::new();
            for (key, value) in [
                ("diagnostic.reason", "route_tuning"),
                ("diagnostic.kind", "waypoint_telemetry"),
                ("run.id", run_id),
                ("task.name", task_label),
                ("route.id", route_id),
                ("route.hash", route_hash),
                ("route.map", route_map),
                ("route.executor", executor),
                ("waypoint.action", wp_action),
                ("waypoint.outcome", wp_outcome),
                ("waypoint.direction", wp_direction),
                ("waypoint.next_outcome", wp_next_outcome),
            ] {
                if !value.is_empty() {
                    wp_attrs.insert(key.to_string(), bounded_log_attribute(value).into());
                }
            }
            wp_attrs.insert("task.id".to_string(), obsyc_task_id.into());
            for (field, attr_key) in [
                ("index", "waypoint.index"),
                ("overshoot_retries", "waypoint.overshoot_retries"),
                ("turnback_count", "waypoint.turnback_count"),
                ("turnback_ms", "waypoint.turnback_ms"),
                ("moving_turns", "waypoint.moving_turns"),
                ("stationary_turns", "waypoint.stationary_turns"),
                ("turn_stop_ms", "waypoint.turn_stop_ms"),
                ("unstuck_count", "waypoint.unstuck_count"),
                ("heading_rechecks", "waypoint.heading_rechecks"),
                ("map_recoveries", "waypoint.map_recoveries"),
                ("forward_steps", "waypoint.forward_steps"),
                ("action_gain", "waypoint.action_gain"),
                ("next_turnbacks", "waypoint.next_turnbacks"),
            ] {
                if let Some(val) = wp.get(field).and_then(|v| v.as_i64()) {
                    wp_attrs.insert(attr_key.to_string(), val.into());
                }
            }
            for (field, attr_key) in [
                ("precise", "waypoint.precise"),
                ("reached", "waypoint.reached"),
                ("crossed", "waypoint.crossed"),
                ("jump", "waypoint.jump"),
                ("action_ok", "waypoint.action_ok"),
            ] {
                if let Some(val) = wp.get(field).and_then(|v| v.as_bool()) {
                    wp_attrs.insert(attr_key.to_string(), val.into());
                }
            }
            for (field, attr_key) in [
                ("configured_radius", "waypoint.configured_radius"),
                ("radius", "waypoint.radius"),
                ("pass_radius", "waypoint.pass_radius"),
                ("closest_miss_dist", "waypoint.closest_miss_dist"),
                ("dx", "waypoint.dx"),
                ("dy", "waypoint.dy"),
                ("dist", "waypoint.dist"),
                ("cross_track", "waypoint.cross_track"),
                ("along_track", "waypoint.along_track"),
                ("max_cross_track", "waypoint.max_cross_track"),
                ("next_max_cross_track", "waypoint.next_max_cross_track"),
                ("segment_t", "waypoint.segment_t"),
                ("stop_drift", "waypoint.stop_drift"),
                ("drift_dx", "waypoint.drift_dx"),
                ("drift_dy", "waypoint.drift_dy"),
            ] {
                if let Some(val) = wp.get(field).and_then(|v| v.as_f64()) {
                    if val.is_finite() {
                        wp_attrs.insert(attr_key.to_string(), val.into());
                    }
                }
            }
            if let Some(target) = wp.get("target").and_then(|v| v.as_array()) {
                if let (Some(tx), Some(ty)) = (
                    target.first().and_then(|v| v.as_f64()),
                    target.get(1).and_then(|v| v.as_f64()),
                ) {
                    if tx.is_finite() && ty.is_finite() {
                        wp_attrs.insert("waypoint.target_x".to_string(), tx.into());
                        wp_attrs.insert("waypoint.target_y".to_string(), ty.into());
                    }
                }
            }
            if let Some(actual) = wp.get("actual").and_then(|v| v.as_array()) {
                if let (Some(ax), Some(ay)) = (
                    actual.first().and_then(|v| v.as_f64()),
                    actual.get(1).and_then(|v| v.as_f64()),
                ) {
                    if ax.is_finite() && ay.is_finite() {
                        wp_attrs.insert("waypoint.actual_x".to_string(), ax.into());
                        wp_attrs.insert("waypoint.actual_y".to_string(), ay.into());
                    }
                }
            }
            if let Some(tid) = trace_id {
                wp_attrs.insert("trace.id".to_string(), tid.to_string().into());
            }
            if let Some(sid) = span_id {
                let sid_str = sid.to_string();
                wp_attrs.insert("span.id".to_string(), sid_str.clone().into());
                wp_attrs.insert("parent_span_id".to_string(), sid_str.into());
            }

            if let Ok(body) = serde_json::to_string(wp) {
                if diagnostic_log_fits(&body, &wp_attrs, trace_id, timestamp) {
                    let level = if wp_outcome == "clean" {
                        sentry::protocol::LogLevel::Info
                    } else {
                        sentry::protocol::LogLevel::Warn
                    };
                    sentry::Hub::current().capture_log(sentry::protocol::Log {
                        level,
                        body,
                        trace_id,
                        timestamp,
                        severity_number: None,
                        attributes: wp_attrs,
                    });
                }
            }
        }
    }
}

/// `Scope::apply_to_log` in `sentry-core` unconditionally overwrites `log.trace_id`
/// with the active scope's span or propagation context. Diagnostic logs are sent from
/// the detached failure worker after the task span has closed, so restore the run's
/// recorded `trace.id` attribute before queueing the log record.
pub(super) fn preserve_trace(mut log: sentry::protocol::Log) -> Option<sentry::protocol::Log> {
    if let Some(trace_id) = log
        .attributes
        .get("trace.id")
        .and_then(|attribute| attribute.0.as_str())
        .and_then(|value| value.parse::<sentry::protocol::TraceId>().ok())
    {
        log.trace_id = Some(trace_id);
    }
    if let Some((status, reason)) = super::current_integrity_tags() {
        log.attributes
            .insert("integrity.status".into(), status.into());
        log.attributes
            .insert("integrity.reason".into(), reason.into());
    }
    Some(log)
}

fn build_diagnostic_log_records(
    source: &task_diagnostics::DiagnosticLog,
    context: DiagnosticLogContext<'_>,
) -> Vec<sentry::protocol::Log> {
    let mut attributes = sentry::protocol::Map::new();
    let mut attributes_truncated = false;
    for (key, value) in [
        ("diagnostic.reason", "task_failure"),
        ("diagnostic.source", source.source.as_str()),
        ("diagnostic.kind", source.kind),
        ("sentry.event_id", context.event_id),
        ("run.id", context.run_id),
        ("task.name", context.task_name),
        ("failure.node", context.failure_node),
        ("failure.stage", context.failure_stage),
    ] {
        let bounded = bounded_log_attribute(value);
        attributes_truncated |= bounded != value;
        attributes.insert(key.to_string(), bounded.into());
    }
    attributes.insert("task.id".to_string(), context.obsyc_task_id.into());
    attributes.insert("log.raw_bytes".to_string(), source.raw_bytes.into());
    // Use the widest possible integers while sizing chunks. The real index/count
    // values below can only make the final serialized records smaller.
    attributes.insert("log.chunk_index".to_string(), u64::MAX.into());
    attributes.insert("log.chunk_count".to_string(), u64::MAX.into());
    if attributes_truncated {
        attributes.insert("diagnostic.attributes_truncated".to_string(), true.into());
    }
    if let Some(trace_id) = context.trace_id {
        attributes.insert("trace.id".to_string(), trace_id.to_string().into());
    }
    if let Some(span_id) = context.span_id {
        let span_id = span_id.to_string();
        attributes.insert("span.id".to_string(), span_id.clone().into());
        attributes.insert("parent_span_id".to_string(), span_id.into());
    }

    let timestamp = SystemTime::now();
    let chunks = serialized_log_chunks(&source.content, &attributes, context.trace_id, timestamp);
    let chunk_count = chunks.len() as u64;
    chunks
        .into_iter()
        .enumerate()
        .map(|(index, chunk)| {
            let mut chunk_attributes = attributes.clone();
            chunk_attributes.insert("log.chunk_index".to_string(), (index as u64).into());
            chunk_attributes.insert("log.chunk_count".to_string(), chunk_count.into());
            sentry::protocol::Log {
                level: diagnostic_log_level(chunk),
                body: chunk.to_string(),
                trace_id: context.trace_id,
                timestamp,
                severity_number: None,
                attributes: chunk_attributes,
            }
        })
        .collect()
}

fn serialized_log_chunks<'a>(
    value: &'a str,
    attributes: &sentry::protocol::Map<String, sentry::protocol::LogAttribute>,
    trace_id: Option<sentry::protocol::TraceId>,
    timestamp: SystemTime,
) -> Vec<&'a str> {
    if value.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut start = 0;
    while start < value.len() {
        let mut candidate_end = value
            .len()
            .min(start.saturating_add(MAX_SERIALIZED_DIAGNOSTIC_LOG_BYTES));
        while candidate_end > start && !value.is_char_boundary(candidate_end) {
            candidate_end -= 1;
        }
        if candidate_end == start {
            candidate_end += value[start..]
                .chars()
                .next()
                .expect("start is before the string end")
                .len_utf8();
        }

        let mut boundaries: Vec<usize> = value[start..candidate_end]
            .char_indices()
            .skip(1)
            .map(|(offset, _)| start + offset)
            .collect();
        boundaries.push(candidate_end);

        let mut low = 0;
        let mut high = boundaries.len();
        let mut best = None;
        while low < high {
            let middle = low + (high - low) / 2;
            let end = boundaries[middle];
            if diagnostic_log_fits(&value[start..end], attributes, trace_id, timestamp) {
                best = Some(end);
                low = middle + 1;
            } else {
                high = middle;
            }
        }

        let end = best.expect("bounded diagnostic attributes leave room for one character");
        chunks.push(&value[start..end]);
        start = end;
    }
    chunks
}

fn diagnostic_log_fits(
    body: &str,
    attributes: &sentry::protocol::Map<String, sentry::protocol::LogAttribute>,
    trace_id: Option<sentry::protocol::TraceId>,
    timestamp: SystemTime,
) -> bool {
    let record = sentry::protocol::Log {
        // Fatal is one of the longest serialized level names, so this is a safe
        // sizing proxy for the level inferred after splitting.
        level: sentry::protocol::LogLevel::Fatal,
        body: body.to_string(),
        trace_id,
        timestamp,
        severity_number: None,
        attributes: attributes.clone(),
    };
    serde_json::to_vec(&record)
        .is_ok_and(|serialized| serialized.len() <= MAX_SERIALIZED_DIAGNOSTIC_LOG_BYTES)
}

fn bounded_log_attribute(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if character.is_control() {
                '\u{fffd}'
            } else {
                character
            }
        })
        .take(MAX_DIAGNOSTIC_LOG_ATTRIBUTE_CHARACTERS)
        .collect()
}

fn diagnostic_log_level(content: &str) -> sentry::protocol::LogLevel {
    let upper = content.to_ascii_uppercase();
    if upper.contains("[FTL]") || upper.contains("[FATAL]") {
        sentry::protocol::LogLevel::Fatal
    } else if upper.contains("[ERR]") || upper.contains("[ERROR]") {
        sentry::protocol::LogLevel::Error
    } else if upper.contains("[WRN]") || upper.contains("[WARN]") {
        sentry::protocol::LogLevel::Warn
    } else if upper.contains("[DBG]") || upper.contains("[DEBUG]") {
        sentry::protocol::LogLevel::Debug
    } else {
        sentry::protocol::LogLevel::Info
    }
}
