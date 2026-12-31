"""Fixed-camera tree route. Start one cell below the first chopping spot."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import math
from typing import Literal, NamedTuple

import cv2
import numpy as np

from obsyc.agent.client_events import report_tree_count
from obsyc.agent.img_types import Frame
from . import tree_chopping as tc


# Distance from the outer tree row to the horizontal crossing, in cells.
_TOP_CLEARANCE = 2
_BOTTOM_CLEARANCE = 1


class Step(NamedTuple):
    kind: Literal["turn", "walk", "chop"]
    direction: str
    ms: int


@dataclass(frozen=True)
class BlindLayout:
    rows: int = 4
    columns: int = 4
    spacing: int = 1  # Empty cells between adjacent trees, excluding both trunks.
    # Both crossing spans include the departure and arrival cells.
    across: int = 5
    bridge: int = 2
    up_ms: int = 240
    down_ms: int = 240
    side_ms: int = 240
    turn_ms: int = 20
    pickup_ms: int = 1000
    side: str = "right"
    turn_wait_ms: int = 500
    face_wait_ms: int = 500
    pickup_wait_ms: int = 1000
    chop_hold_s: float = 1.5
    auto_eat: bool = True
    auto_pickup: bool = True
    pickup_on_move: bool = False

    @classmethod
    def parse(cls, params: Mapping[str, object]) -> BlindLayout:
        defaults = cls()

        def integer(key: str, maximum: int, minimum: int = 1) -> int:
            raw = str(params.get(key, getattr(defaults, key))).strip()
            if len(raw) > 4 or not raw.isdecimal() or not minimum <= int(raw) <= maximum:
                raise ValueError(f"{key} 应为 {minimum}–{maximum} 的整数")
            return int(raw)

        side = str(params.get("side", defaults.side))
        if side not in ("left", "right"):
            raise ValueError("首列方向应为 left 或 right")
        # Legacy chop-hold/pickup parameters from the white-line route are present in the shared
        # pipeline node; keep blind_chop_hold_s isolated while sharing the unified auto_eat toggle
        # (with legacy blind_auto_eat still honored when explicitly supplied).
        try:
            hold = float(str(params.get("blind_chop_hold_s", defaults.chop_hold_s)))
        except ValueError:
            hold = defaults.chop_hold_s
        if not math.isfinite(hold) or hold <= 0:
            hold = defaults.chop_hold_s
        if "blind_auto_eat" in params:
            auto_eat = params["blind_auto_eat"]
            if not isinstance(auto_eat, bool):
                raise ValueError("blind_auto_eat 必须是布尔值")
        else:
            auto_eat = params.get("auto_eat", defaults.auto_eat)
            if not isinstance(auto_eat, bool):
                raise ValueError("auto_eat 必须是布尔值")
        auto_pickup = params.get("auto_pickup", defaults.auto_pickup)
        if not isinstance(auto_pickup, bool):
            raise ValueError("auto_pickup 必须是布尔值")
        pickup_on_move = params.get("pickup_on_move", defaults.pickup_on_move)
        if not isinstance(pickup_on_move, bool):
            raise ValueError("pickup_on_move 必须是布尔值")
        return cls(
            auto_pickup=auto_pickup,
            pickup_on_move=auto_pickup and pickup_on_move,
            chop_hold_s=min(15.0, max(1.0, hold)), auto_eat=auto_eat,
            face_wait_ms=integer("face_wait_ms", 999, 0),
            turn_wait_ms=integer("turn_wait_ms", 2000, 0),
            pickup_wait_ms=integer("pickup_wait_ms", 5000, 0),
            rows=integer("rows", 99), columns=integer("columns", 99), spacing=integer("spacing", 19, 0),
            across=integer("across", 21, 2), bridge=integer("bridge", 21, 2), up_ms=integer("up_ms", 999),
            down_ms=integer("down_ms", 999), side_ms=integer("side_ms", 999), turn_ms=integer("turn_ms", 99),
            pickup_ms=integer("pickup_ms", 5000, 200), side=side,
        )

    def route(self) -> Iterator[Step]:
        # Both crossings continue in the same direction. Only the tree side alternates.
        for col in range(self.columns):
            up = col % 2 == 0
            lane = "forward" if up else "backward"
            tree = "east" if up == (self.side == "right") else "west"
            cell_ms = self.up_ms if up else self.down_ms
            entry_cells = _BOTTOM_CLEARANCE if up else _TOP_CLEARANCE
            yield Step("turn", lane, self.turn_ms)
            yield Step("walk", lane, entry_cells * cell_ms)
            for row in range(self.rows):
                if row:
                    yield Step("walk", lane, (self.spacing + 1) * cell_ms)
                yield Step("chop", tree, self.turn_ms)
                if row + 1 == self.rows and col + 1 == self.columns:
                    return
                yield Step("turn", lane, self.turn_ms)
            # Clear the trees first. Release the turn tap before holding for the entire crossing.
            exit_cells = _TOP_CLEARANCE if up else _BOTTOM_CLEARANCE
            yield Step("walk", lane, exit_cells * cell_ms)
            yield Step("turn", self.side, self.turn_ms)
            crossing = (self.across if up else self.bridge) - 1
            yield Step("walk", self.side, crossing * self.side_ms)


def _background_shift(before: Frame | None, after: Frame | None) -> str:
    """Estimate screen translation, not world distance. Reject weak or ambiguous matches."""
    if not isinstance(before, np.ndarray) or not isinstance(after, np.ndarray) or before.shape != after.shape:
        return "无对照帧"
    h, w = before.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    # Exclude the HUD, player, swing and interaction prompt. Keep widely separated scenery.
    mask[h // 6:5 * h // 6, w // 6:5 * w // 6] = 255
    mask[:, 2 * w // 5:3 * w // 5] = 0
    try:
        orb = cv2.ORB.create(nfeatures=1400, fastThreshold=12)
        a, da = orb.detectAndCompute(before, mask)
        b, db = orb.detectAndCompute(after, mask)
        if da is None or db is None or len(db) < 2:
            return "纹理不足"
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
        good = [m for m, n in pairs if m.distance < 0.72 * n.distance]
        if len(good) < 12:
            return "匹配不足"
        src = np.array([a[m.queryIdx].pt for m in good], np.float32)
        dst = np.array([b[m.trainIdx].pt for m in good], np.float32)
        delta = dst - src
        median = np.median(delta, axis=0)
        keep = np.linalg.norm(delta - median, axis=1) <= 8.0
        count = int(np.count_nonzero(keep))
        if count < max(10, len(good) * 0.55) or float(np.ptp(src[keep, 0])) < w * 0.25:
            return "匹配分散"
        dx, dy = np.median(delta[keep], axis=0)
        return f"Δx={dx:+.1f}, Δy={dy:+.1f}px ({count}/{len(good)})"
    except cv2.error:
        return "无法匹配"


def run_blind_tree_route(
    runtime: tc.Runtime, layout: BlindLayout,
) -> bool:
    adapter = runtime._foreground_input()
    vision = tc.TreeChoppingVision(profile=runtime.display_profile)
    food = tc.FoodVision(runtime=runtime)
    pickup = (
        tc.PickupDetector(horizontal_scale_fn=lambda: getattr(runtime, "capture_horizontal_scale", 1.0))
        if layout.auto_pickup else None
    )
    pickup_hold_s = layout.pickup_ms / 1000 if layout.auto_pickup else None
    dialogue = tc.DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale)
    total = layout.rows * layout.columns
    done = 0
    try:
        if runtime.stopped or not tc.ensure_axe_equipped(runtime, adapter, vision):
            return False
        tc._ensure_walk_mode(runtime, adapter, runtime.capture())
        runtime.log(f"盲砍：{layout.columns} 列 × {layout.rows} 行，每棵挥斧 {layout.chop_hold_s:g} 秒，{tc.pickup_plan_zh(pickup_hold_s)}。")
        previous_pickup: list[Frame] = []
        walk_ms = 0
        for step in layout.route():
            if runtime.stopped:
                return False
            if step.kind == "turn":
                tc._hold_binding_timed(adapter, step.direction, step.ms / 1000)
                runtime.sleep(layout.turn_wait_ms / 1000)
                continue
            if step.kind == "walk":
                # Runtime splits waits over 8 s without releasing the movement key.
                if not runtime.hold_key(step.direction, step.ms / 1000):
                    return False
                walk_ms = step.ms
                runtime.sleep(0.25)
                if layout.pickup_on_move and pickup is not None and not runtime.stopped:
                    frame = runtime.capture()
                    if frame is not None:
                        tc.pickup_on_walk_frame(runtime, adapter, pickup, frame)
                continue
            frame = runtime.capture()
            if frame is not None and tc._has_vitality_exhausted_toast(runtime, frame):
                runtime.log("盲砍停止：联机生机值耗尽。")
                return True
            if frame is None:
                runtime.log("盲砍停止：画面不可用。")
                return False
            # Reuse the same frames as the safety checks. Never take a screenshot during a hold.
            column, row = divmod(done, layout.rows)
            if row and previous_pickup:
                shift = _background_shift(previous_pickup[0], frame)
                runtime.log(f"盲砍测距 列{column + 1} 第{row}→{row + 1}棵 回正及移动 {walk_ms}ms 背景 {shift}", detail=True)
            previous_pickup.clear()
            outcome, _, _ = tc._execute_chop_and_pickup(
                runtime, adapter, vision, food, pickup, dialogue, ref_frame=frame, grid=None,
                forced_tree_dir=step.direction, face_seconds=step.ms / 1000, on_pickup_frame=previous_pickup.append,
                face_wait_s=layout.face_wait_ms / 1000, pickup_wait_s=layout.pickup_wait_ms / 1000,
                chop_hits=tc.DEFAULT_CHOP_HITS, chop_interval_s=tc.DEFAULT_CHOP_INTERVAL_S,
                chop_hold_s=layout.chop_hold_s, pickup_hold_s=pickup_hold_s, auto_eat=layout.auto_eat,
            )
            if not runtime.stopped and outcome in ("no_stamina", "vitality_exhausted"):
                return not food.metrics.blocked
            if runtime.stopped or outcome != "ok":
                runtime.log(f"盲砍停止：第 {done + 1} 个点位返回 {outcome}。")
                return False
            if previous_pickup:
                shift = _background_shift(frame, previous_pickup[0])
                runtime.log(f"盲砍测距 列{column + 1} 第{row + 1}棵 面树至本棵结束 背景 {shift}", detail=True)
            done += 1
            report_tree_count(done, "actions")
            runtime.log(f"盲砍：已完成 {done}/{total} 个点位。")
        return not runtime.stopped
    except tc.NavigationError:
        if runtime.stopped:
            tc._log_stopped_summary(runtime, done)
        raise
    finally:
        adapter.release()
        from obsyc.agent.telemetry import record_task_metrics

        record_task_metrics(trees_chopped=done)
