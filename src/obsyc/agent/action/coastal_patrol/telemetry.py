from __future__ import annotations

from collections.abc import Mapping
from obsyc.agent.time_budget import TimeBudget


def _build_coastal_tracker_meta(
    *,
    target_quality: str,
    cast_strategy_key: str,
    obsyc_task_id: int | None,
    motion_lead: bool,
    adaptive_predict: bool,
) -> dict[str, object]:
    meta: dict[str, object] = {
        "target_quality": target_quality,
        "cast_strategy": cast_strategy_key,
        "obsyc_task_id": obsyc_task_id,
    }
    if cast_strategy_key == "adaptive_flick":
        meta["motion_lead"] = motion_lead
    elif cast_strategy_key == "independent_reticle":
        meta["cast_aim_adaptive_predict"] = adaptive_predict
    return meta


def _build_coastal_telemetry_extra(
    *,
    budget: TimeBudget | None,
    aim_s: float,
    cast_strategy_key: str,
    motion_lead: bool,
    cast_aim_adaptive_predict: bool,
    cast_aim_status: Mapping[str, object] | None,
) -> dict[str, object]:
    extra: dict[str, object] = {}
    aim_rounded = round(aim_s, 1)
    if aim_rounded > 0.0:
        extra["aim_s"] = aim_rounded
    if budget is not None:
        bite_s = round(budget.get("bite_wait") + budget.get("settle"), 1)
        reel_s = round(budget.get("reel"), 1)
        eat_s = round(budget.get("eat"), 1)
        verify_s = round(budget.get("verify"), 1)
        pier_s = round(budget.get("pier"), 1)
        if bite_s > 0.0:
            extra["bite_s"] = bite_s
        if reel_s > 0.0:
            extra["reel_s"] = reel_s
        if eat_s > 0.0:
            extra["eat_s"] = eat_s
        if verify_s > 0.0:
            extra["verify_s"] = verify_s
        if pier_s > 0.0:
            extra["pier_s"] = pier_s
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
    return extra
