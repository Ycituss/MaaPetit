"""各砍树路线共用的输入释放、步行模式与安全进食。"""
from __future__ import annotations

from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.stamina import FoodVision, StaminaReady, StaminaService, ToolIdlePolicy
from obsyc.agent.telemetry import record_task_metrics
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation.beacon_nav import _is_sprinting
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.tree_chopping.vision import TreeChoppingVision


def hold_binding_timed(adapter: ForegroundInput, binding_name: str, seconds: float) -> None:
    """Hold a single logical `GameKeys` key or mouse button for `seconds`, always releasing it."""
    dur = float(seconds)
    if dur <= 0.0:
        return
    adapter.check()
    with adapter.pressed(binding_name):
        adapter.wait(dur, restore=False)


def ensure_walk_mode(runtime: Runtime, adapter: ForegroundInput, frame: Frame | None) -> None:
    """Disable sprint if active so grid-cell micro-steps never overshoot corners."""
    if frame is None or not _is_sprinting(
        frame,
        vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
        horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
    ):
        return
    hold_binding_timed(adapter, "toggle_run", .04)
    runtime.sleep(0.08)


def ensure_stamina(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    food_vision: FoodVision,
    frame: Frame | None,
    *,
    auto_eat: bool,
    force_eat: bool = False,
    dialogue_detector: DialogueDetector | None = None,
    attempts: int = 0,
) -> tuple[bool, int, Frame | None]:
    if frame is None:
        return True, 0, frame
    service = StaminaService(runtime, food_vision, auto_eat=auto_eat)
    policy = ToolIdlePolicy(
        is_idle=lambda img: not vision.tool_tab_ready or vision.is_tool_visible(img, runtime=runtime),
        dialogue=(lambda img: dialogue_detector.detect(img) is not None) if dialogue_detector else None,
        release_controls=adapter.release, label="自动砍树",
    )
    result = (service.fallback_eat(frame, policy=policy, attempts=attempts) if force_eat
              else service.ensure(frame, policy=policy))
    if service.metrics.failure or service.metrics.counts:
        record_task_metrics(**service.metrics.summary())
    if isinstance(result, StaminaReady):
        return True, result.eats_added, result.frame
    return False, 0, result.frame
