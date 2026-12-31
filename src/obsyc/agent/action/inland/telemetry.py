from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.fishing_stats import FishingSessionTracker
from obsyc.agent.time_budget import TimeBudget
from .state import _SessionCounters
from .patrol import _ContinuousLinePatrol


def _inland_stop_code(counters: _SessionCounters, stopped: bool) -> str:
    if stopped:
        return "stopped"
    if counters.eat_metrics.blocked:
        return counters.eat_metrics.stop_code
    if counters.telemetry_stop_reason:
        return counters.telemetry_stop_reason
    if counters.eat_metrics.failure or counters.stop_reason == "联机生机值已耗尽":
        return "stamina_exhausted"
    return "user_goal" if counters.stop_reason else "completed"


def _emit_inland_telemetry(
    counters: _SessionCounters,
    *,
    runtime: Runtime,
    patrol: _ContinuousLinePatrol,
    budget: TimeBudget | None,
    target_quality: str,
    cast_strategy_key: str,
    patrol_strategy: str = "white_line",
    route_end_mode: str,
    enable_sprint: bool,
    line_model: str,
    seg_backend: str,
    motion_lead: bool = False,
    cast_aim_adaptive_predict: bool = False,
    cast_aim_status: Mapping[str, object] | None = None,
    knock_sound_requested: bool = False,
    knock_sound_active: bool = False,
    water_plan_state: Mapping[str, object] | None = None,
) -> None:
    from obsyc.agent.telemetry import MAX_DICT_KEYS, record_task_metrics

    t_stop_reason = _inland_stop_code(counters, runtime.stopped)
    extra: dict[str, object] = {}
    if budget is not None:
        seg_stats = budget.stats("seg")
        if int(seg_stats["count"]) > 0:
            extra["seg_ms_p50"] = round(float(seg_stats["p50_ms"]), 1)
            extra["seg_ms_p95"] = round(float(seg_stats["p95_ms"]), 1)
        patrol_s = round(budget.get("patrol"), 1)
        approach_s = round(budget.get("approach"), 1)
        aim_s = round(budget.get("aim"), 1)
        bite_s = round(budget.get("bite_wait") + budget.get("settle"), 1)
        reel_s = round(budget.get("reel"), 1)
        eat_s = round(budget.get("eat"), 1)
        if patrol_s > 0.0:
            extra["patrol_s"] = patrol_s
        if approach_s > 0.0:
            extra["approach_s"] = approach_s
        if aim_s > 0.0:
            extra["aim_s"] = aim_s
        if bite_s > 0.0:
            extra["bite_s"] = bite_s
        if reel_s > 0.0:
            extra["reel_s"] = reel_s
        if eat_s > 0.0:
            extra["eat_s"] = eat_s
        phase_detail: dict[str, object] = {}
        for b_key, d_key, digits in (
            ("cast", "cast_s", 1),
            ("bite_wait", "bite_wait_s", 1),
            ("reel", "reel_s", 1),
            ("settle", "settle_s", 1),
            ("seg_in_aim", "seg_in_aim_s", 2),
            ("guard", "guard_s", 1),
            ("patrol_scan", "patrol_scan_s", 1),
            ("confirm", "confirm_s", 1),
            ("pitch", "pitch_s", 1),
            ("retract", "retract_s", 1),
        ):
            val = round(budget.get(b_key), digits)
            if val > 0.0:
                phase_detail[d_key] = val
        aim_ticks = int(budget.count("aim_tick"))
        if aim_ticks > 0:
            phase_detail["aim_ticks"] = aim_ticks
        phase_parts = [
            f"{label}={val:.1f}s"
            for label, val in (
                ("巡逻", patrol_s),
                ("靠岸回线", approach_s),
                ("瞄准", aim_s),
                ("抛竿确认", round(budget.get("cast"), 1)),
                ("等咬钩", round(budget.get("bite_wait"), 1)),
                ("收线", reel_s),
                ("结算", round(budget.get("settle"), 1)),
                ("进食", eat_s),
            )
            if val > 0.0
        ]
        if phase_parts:
            log_fn = getattr(runtime, "log", None)
            if callable(log_fn):
                log_fn(f"阶段耗时明细：{'，'.join(phase_parts)}。", detail=True, after_stop=True)
    else:
        phase_detail = {}
    if counters.hud_recheck_false_stops > 0:
        extra["hud_recheck_false_stops"] = counters.hud_recheck_false_stops
    if counters.miss_causes:
        extra["miss_causes"] = dict(counters.miss_causes)
    if knock_sound_requested:
        extra["knock_sound_active"] = knock_sound_active
    if cast_strategy_key == "adaptive_flick":
        extra["motion_lead"] = motion_lead
    elif cast_strategy_key == "independent_reticle":
        extra["cast_aim_adaptive_predict"] = cast_aim_adaptive_predict
        if cast_aim_status:
            src = cast_aim_status.get("source")
            if isinstance(src, str) and src:
                extra["cast_aim_source"] = src
            raw_cal_s = cast_aim_status.get("cal_s")
            if isinstance(raw_cal_s, (int, float)) and float(raw_cal_s) > 0.0:
                extra["cast_aim_cal_s"] = round(float(raw_cal_s), 1)
    if patrol_strategy == "water_edge" and water_plan_state is not None:
        raw_plan = water_plan_state.get("plan_ticks", 0)
        raw_fb = water_plan_state.get("fallback_ticks", 0)
        plan_ticks = int(raw_plan) if isinstance(raw_plan, (int, float)) else 0
        fallback_ticks = int(raw_fb) if isinstance(raw_fb, (int, float)) else 0
        if plan_ticks > 0:
            extra["water_edge_fallback_ratio"] = round(fallback_ticks / plan_ticks, 3)
            extra["water_edge_fallback_ticks"] = fallback_ticks
    eat_summary = counters.eat_metrics.summary()
    bite_perf = counters.bite_stats.to_telemetry()
    metrics_payload: dict[str, object] = {
        k: v
        for k, v in {
            "mode": "inland_lake",
            "casts": counters.casts,
            "catches": counters.catches,
            "gold_catches": counters.gold_catches,
            "eats": counters.eats,
            "grid_steps": patrol.grid_steps,
            "aim_cancels": counters.aim_cancels,
            "cancel_reasons": dict(counters.cancel_reasons),
            "escaped": counters.escaped,
            "misses": counters.misses,
            "timeouts": counters.misses,
            "target_quality": target_quality,
            "patrol_strategy": patrol_strategy,
            "cast_strategy": cast_strategy_key,
            "knock_sound_gate": knock_sound_requested,
            "route_end_mode": route_end_mode,
            "enable_sprint": enable_sprint,
            "line_model": line_model,
            "seg_backend": seg_backend,
            "stop_reason": t_stop_reason,
            "bite_perf": bite_perf,
            **eat_summary,
            **extra,
        }.items()
        if v is not None
    }
    # Reserve top-level key budget (<=MAX_DICT_KEYS in telemetry._sanitize_value) for all upstream fields first.
    if phase_detail and len(metrics_payload) < MAX_DICT_KEYS:
        metrics_payload["phase_detail"] = phase_detail
    record_task_metrics(**metrics_payload)


def _finish_inland_tracker(
    runtime: Runtime,
    tracker: FishingSessionTracker,
    counters: _SessionCounters,
    harvest_counts: Counter[str],
    *,
    interrupted: bool = False,
) -> None:
    finish_status = (
        "stopped"
        if runtime.stopped or counters.bank_failed or counters.stop_reason in ("手动停止", "丢失白线")
        else (
            "interrupted"
            if interrupted or counters.eat_metrics.blocked or counters.telemetry_stop_reason in ("overlay_blocked", "network_disconnected")
            else "completed"
        )
    )
    tracker.finish(
        status=finish_status,
        stop_reason=counters.stop_reason,
        casts=counters.casts,
        catches=counters.catches,
        gold_catches=counters.gold_catches,
        eats=counters.eats,
        escaped=counters.escaped,
        timeouts=counters.misses,
        fish=harvest_counts,
    )


def _build_inland_tracker_meta(
    *,
    target_quality: str,
    cast_strategy_key: str,
    route_end_mode: str,
    patrol_strategy: str,
    active_line_model: str,
    patrol_profile: str,
    obsyc_task_id: int | None,
    knock_sound_gate: bool,
    motion_lead: bool,
    adaptive_predict: bool,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "target_quality": target_quality,
        "cast_strategy": cast_strategy_key,
        "route_end_mode": route_end_mode,
        "patrol_strategy": patrol_strategy,
        "knock_sound_gate": knock_sound_gate,
        "line_model": active_line_model,
        "patrol_profile": patrol_profile,
        "obsyc_task_id": obsyc_task_id,
    }
    if cast_strategy_key == "adaptive_flick":
        meta["motion_lead"] = motion_lead
    elif cast_strategy_key == "independent_reticle":
        meta["cast_aim_adaptive_predict"] = adaptive_predict
    return meta
