"""Shared parsing, validation and execution of configured movement steps."""
from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import re

from obsyc.agent.daily.runtime import Runtime

MovementStep = tuple[str, float]
_MOVEMENT_DIRECTIONS = ("forward", "backward", "left", "right", "wait")


def _no_deadline() -> bool:
    return False


def parse_movement_steps(
    params: Mapping[str, object],
    *,
    default_steps: tuple[MovementStep, ...] = (),
) -> tuple[MovementStep, ...]:
    """Parse and validate an ordered list of movement/wait steps from action params.

    ``params["movements"]`` accepts either a JSON-encoded list string or a list value.
    When the key is absent, ``default_steps`` is returned unchanged.
    """
    if "movements" not in params:
        return default_steps
    route = params["movements"]
    if isinstance(route, str):
        try:
            route = json.loads(route)
        except json.JSONDecodeError as error:
            raise ValueError("移动步骤必须是 JSON 列表。") from error
    if not isinstance(route, list):
        raise ValueError("移动步骤必须是列表。")
    steps: list[MovementStep] = []
    for index, step in enumerate(route, 1):
        if not isinstance(step, list) or len(step) != 2:
            raise ValueError(f"第 {index} 步格式无效。")
        direction, duration = step
        if not isinstance(direction, str) or not isinstance(duration, (str, int, float)):
            raise ValueError(f"第 {index} 步格式无效。")
        if direction == "off":
            continue
        if direction not in _MOVEMENT_DIRECTIONS:
            raise ValueError(f"第 {index} 步方向无效。")
        raw = str(duration).strip()
        if not re.fullmatch(r"(?:0|[1-9][0-9]?)(?:[.][0-9]{1,2})?", raw) or not 0.01 <= float(raw) <= 30:
            raise ValueError(f"第 {index} 步时长应为 0.01 到 30 秒，最多两位小数。")
        steps.append((direction, float(raw)))
    return tuple(steps)


def run_movement_steps(
    runtime: Runtime,
    steps: tuple[MovementStep, ...],
    *,
    expired: Callable[[], bool] = _no_deadline,
) -> bool:
    """Execute movement/wait steps in order, stopping immediately on deadline or failure."""
    for direction, seconds in steps:
        if expired() or runtime.stopped:
            return False
        if direction == "wait":
            runtime.sleep(seconds)
        elif not runtime.hold_key(direction, seconds):
            return False
    return not (expired() or runtime.stopped)
