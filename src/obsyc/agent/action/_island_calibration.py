"""建图初始化 P0 小工具：标定回退守卫（不覆盖旧标定）与缩图动画帧差落稳。

被 `agent/action/island_map.py` 的两处调用消费，逻辑保持纯函数/薄适配层，便于离线单测：
- `preserve_calibration_if_fallback`：`run_island_map_init` 写盘前若本次自动标定回退为默认值，
  而历史标定已生效，则保留历史值（仅同步最新昵称），避免实机 `calibrated=false/source=default`
  覆盖掉上一次成功标定。
- `wait_zoom_settle`：两次缩图点击后先等 `ZOOM_SETTLE_MIN_WAIT`，再按中心 `640×360` ROI 的
  `mean(|I_t - I_{t-1}|)` 轮询至动画落稳；超时仍返回最后一帧。
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from obsyc.agent.img_types import Frame

# 缩图落稳：中心 ROI、轮询间隔、最多帧数、落稳阈值与最小等待（覆盖 0.9~1.2s 开图动画起势）。
ZOOM_SETTLE_ROI: tuple[int, int] = (640, 360)
ZOOM_SETTLE_INTERVAL = 0.08
ZOOM_SETTLE_MAX_FRAMES = 5
ZOOM_SETTLE_DIFF_THRESH = 1.8
ZOOM_SETTLE_MIN_WAIT = 0.35
# 两次缩图点击之间的间隔：只需让 ObsycFramework 识别为两次独立点击，动画等待交给落稳轮询。
ZOOM_CLICK_POST_DELAY = 0.14
KEEP_PREV_CALIBRATION_LOG = "保留上次有效标定，忽略本次默认回退"


def _center_roi(frame: Frame, size: tuple[int, int]) -> Frame:
    """截取画面中心 `size=(宽, 高)` 区域；画面更小时按实际尺寸收缩。"""
    h, w = int(frame.shape[0]), int(frame.shape[1])
    rw, rh = min(max(1, int(size[0])), w), min(max(1, int(size[1])), h)
    x0, y0 = (w - rw) // 2, (h - rh) // 2
    return frame[y0 : y0 + rh, x0 : x0 + rw]


def frame_settle_delta(
    prev: Frame | None, cur: Frame | None, *, size: tuple[int, int] = ZOOM_SETTLE_ROI,
) -> float:
    """中心 ROI 的平均绝对帧差 `mean(|I_t - I_{t-1}|)`；缺帧/形状不符返回 `inf`（视为未落稳）。"""
    if prev is None or cur is None or prev.shape != cur.shape or cur.size == 0:
        return float("inf")
    pa = _center_roi(prev, size).astype(np.float32)
    ca = _center_roi(cur, size).astype(np.float32)
    if pa.shape != ca.shape or pa.size == 0:
        return float("inf")
    return float(np.mean(np.abs(ca - pa)))


def wait_zoom_settle(
    runtime: Any, *, min_wait: float = ZOOM_SETTLE_MIN_WAIT, interval: float = ZOOM_SETTLE_INTERVAL,
    max_frames: int = ZOOM_SETTLE_MAX_FRAMES, diff_thresh: float = ZOOM_SETTLE_DIFF_THRESH,
    size: tuple[int, int] = ZOOM_SETTLE_ROI,
) -> Frame | None:
    """缩图点击后先等 `min_wait` 让动画起势，再按中心 ROI 帧差轮询落稳；停止返回 `None`。

    无 `sleep` 能力的 runtime（离线桩）无法按 `interval` 节流，忙等会连拍动画同一帧造成误判，
    因此退化为单帧采集（即旧行为）；实机 `Runtime` 始终带 `sleep`，路径不变。
    """
    capture = getattr(runtime, "capture", None)
    if not callable(capture):
        return None
    sleep = getattr(runtime, "sleep", None)
    if not callable(sleep):
        return capture()
    pause = float(min_wait) if min_wait and min_wait > 0.0 else 0.0
    if pause > 0.0:
        sleep(pause)
    step = float(interval) if interval and interval > 0.0 else 0.0
    prev: Frame | None = None
    last: Frame | None = None
    for _ in range(max(1, int(max_frames))):
        if getattr(runtime, "stopped", False):
            return None
        if step > 0.0:
            sleep(step)
        last = capture()
        if frame_settle_delta(prev, last, size=size) < float(diff_thresh):
            return last
        prev = last
    return last


def preserve_calibration_if_fallback(
    prev: dict[str, Any] | None, new: dict[str, Any] | None, log: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """写盘守卫：历史标定已生效而本次仅默认回退时保留历史值（仅同步最新昵称并留日志）。"""
    cur = dict(new or {})
    old = dict(prev or {})
    if not old.get("calibrated") or cur.get("calibrated"):
        return cur
    kept = dict(old)
    name = str(cur.get("self_player_name") or "").strip()
    if name:
        kept["self_player_name"] = name
    if callable(log):
        reason = str(cur.get("fallback_reason") or cur.get("source") or "default")
        log(f"{KEEP_PREV_CALIBRATION_LOG}（本次 source={reason}）")
    return kept
