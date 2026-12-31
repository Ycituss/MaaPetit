"""Clockwise rectangular route. No old bridge markers or 180-degree flips."""

import json
import math
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from obsyc.agent import fishing_vision as fv
from obsyc.agent import inland_fishing_vision as iv
from obsyc.agent.action import inland_lake_fishing as lake
from obsyc.agent.action.pond_fishing import PondFishing, pond_limit_reached
from obsyc.agent.action.pond_pair import PairFishing, pair_grid
from obsyc.agent.action.pond_route import (
    BASE_PPD,
    TURN_CHUNK,
    Lost,
    Patrol,
    PondAborted,
    PondRuntime,
)
from obsyc.agent.action.pond_scan import marginal
from obsyc.agent.daily.clock import server_day_key
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.diagnostics import diagnostic_image
from obsyc.agent.flick_calibration import FlickCalibration, FlickTrial, PondMotion
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_ai import DEFAULT_INLAND_LINE_MODEL
from obsyc.agent.navigation.line_route import ensure_walk_mode
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.stamina import StaminaReady, StaminaService, StaminaStopped, ToolIdlePolicy
from obsyc.agent.stamina.portable import PORTABLE_LOW_THRESHOLD
from obsyc.agent.task_control import FocusLost, TaskStopped
from obsyc.agent.ui_overlays import blocking_popup_cue



def six_water_segmenter():
    return lake.get_inland_segmenter(DEFAULT_INLAND_LINE_MODEL)


@dataclass(frozen=True)
class Station:
    name: str
    ponds: tuple[str, ...]
    heading: str

    @property
    def double(self):
        return len(self.ponds) == 2


# Screen left is south when facing west and north when facing east.
ROUTE = (
    Station("a1", ("A3", "A2"), "西"),
    Station("a2", ("A1",), "北"),
    Station("b1", ("B3", "B2"), "东"),
    Station("b2", ("B1",), "南"),
)


def target_side(pond):
    return {"3": -1, "2": 1, "1": 0}[pond[1]]


def belongs(pond, f):
    """Classify fish in the straight, top-down view, never across the rear bank."""
    # Only the visible bank outlines in a straight 1280x720 view.
    # These are pool boundaries, not a distance-to-player envelope.
    x, y = f.cx, f.cy
    side = target_side(pond)
    if side == 0:
        return 85 < y < 390 and 85 < x < 729
    if side < 0:
        return 80 < y < 447 and 140 + 0.37 * (435 - y) < x < 600
    return 110 < y < 447 and 600 <= x < 1160 - 0.36 * (435 - y)


def water_fractions(mask, station):
    if mask is None or mask.shape[:2] != (720, 1280):
        return 0.0, 0.0
    # The middle of the frame is frequently hidden behind the character.
    # Single stations face the raised pond. Its water ends around y=350.
    # The waterfall below it is not a reliable part of the water mask.
    if station.double:
        left = mask[218:415, 298:554]
        right = mask[218:415, 726:982]
    else:
        left = mask[150:336, 220:670]
        # The raised pond's shaded wall can be segmented as water through
        # x=820. Check the clear ground beyond it, before the right HUD.
        right = mask[218:415, 854:982]
    return float(np.mean(left > 0)), float(np.mean(right > 0))


def valid_water(station, fractions):
    left, right = fractions
    return min(left, right) >= 0.35 if station.double else left >= 0.20 and right < 0.25


def landmark(station, frame):
    """Near-bank foam measured on the two recorded laps at 1280 x 720."""
    h, s, v = cv2.split(cv2.cvtColor(frame[180:500, 260:740], cv2.COLOR_BGR2HSV))
    foam = (v > 137) & (((h >= 76) & (h <= 125) & (s < 186)) | (s < 58))
    if station.double:
        # Water drops vertically near x=600. It must reach the near bank,
        # even if the camera has already picked up the far end of the lane.
        cols = np.flatnonzero(foam[15:127, 250:457].mean(0) > 0.47)
        if not 8 <= len(cols) <= 76:
            return None
        x = 510 + int(np.median(cols))
        if not 538 <= x <= 661:
            return None
        # The avatar's sleeve and the pale wall can briefly mimic the
        # bottom of the waterfall. Check continuity across the whole drop.
        strip = foam[128:240, x - 295 : x - 248].mean(1) > 0.14
        if strip.mean() < 0.68 or strip[-16:].mean() < 0.5:
            return None
        return x
    # The broad horizontal waterfall slides down to y=438..472 on arrival.
    rows = np.flatnonzero(foam[210:317, 22:284].mean(1) > 0.40)
    if not 4 <= len(rows) <= 60:
        return None
    y = 390 + int(np.median(rows))
    return y if 425 <= y <= 483 else None


@dataclass(frozen=True)
class PavementCorner:
    x: int
    y: int
    yaw: float


def edge_stripes(region):
    """Locate opposite Sobel gradients along the two sides of each painted arm."""
    gray = cv2.GaussianBlur(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), (5, 5), 1.05)

    def pair(axis, d):
        # Signed Sobel edge pairs. A bright line has a rising and a falling edge.
        grad = cv2.Sobel(gray, cv2.CV_16S, axis, 1 - axis, ksize=3)
        kernel = np.ones((1, 7) if axis else (7, 1), np.uint8)
        rise = cv2.dilate(grad, kernel)
        fall = cv2.dilate(-grad, kernel)
        width = np.minimum(np.roll(rise, d, axis), np.roll(fall, -d, axis))
        return np.clip(width, 0, 55).astype(np.uint8)

    return pair(0, 8), pair(1, 9)


def bank_edges(frame, station, mark):
    """Canny support along the waterfall and an independent bank edge."""

    def strength(roi, vertical=False):
        im = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        e = cv2.Canny(cv2.GaussianBlur(im, (3, 3), 0.85), 24, 58)
        return np.any(e, axis=1 if vertical else 0).mean()

    if station.double:
        a = strength(frame[194:310, mark - 38 : mark + 38], True)
        b = strength(frame[200:322, 980:1170], True)
    else:
        a = strength(frame[mark - 35 : mark + 35, 250:553])
        b = strength(frame[182:350, 665:769], True)
    return min(a, b) >= 0.80


def pond_water_ok(frame, station, pond, coverage, *, reel=False):
    """Require water where we fish. Never infer an unseen twin is empty."""
    if pond not in station.ponds:
        return False
    left, right = coverage
    if not station.double:
        return valid_water(station, coverage) and (not reel or left >= 0.52)
    threshold = 0.52 if reel else 0.35
    if min(left, right) >= threshold:
        return True
    # Early departure from pond 3 relies on the adjacent pond 2 as well.
    if reel and pond == station.ponds[0]:
        return False
    active = left if pond == station.ponds[0] else right
    if active < threshold:
        return False
    # A bad mask on the other side is tolerable only at a verified double
    # station. Pose and both bank edges provide independent corroboration.
    corner = white_corner(frame)
    if not centered(station, corner):
        return False
    yaw = pair_grid(frame)
    if yaw is None or abs(corner.yaw - yaw) >= 1.8:
        return False
    mark = bank_pose(station, frame, yaw, corner)
    return mark is not None and bank_edges(frame, station, mark)


def white_corner(frame):
    """Top-left corner of the central path seen below and to the right of the avatar."""
    region = frame[520:720, 492:1128]
    across, down = edge_stripes(region)
    # Measure contrast on *both* sides of the paint and require two arms.
    right = cv2.blur(across, (99, 1), anchor=(0, 0))
    bottom = cv2.blur(down, (1, 36), anchor=(0, 0))
    score = np.minimum(right[42:149, 96:532], bottom[58:165, 80:516])
    _, best, _, (i, j) = cv2.minMaxLoc(score)
    if best < 23:
        return None
    x, y = i + 80, j + 42

    def center(profile):
        m = profile.astype(float)
        return float(np.average(np.arange(len(m)), weights=m)) if m.sum() > 0 else None

    pos = []
    for dx in (21, 66, 109):
        slab = across[y - 13 : y + 14, x + dx - 5 : x + dx + 6]
        if slab.mean() < 9:
            return None
        pos.append(y - 13 + center(slab.mean(1)))
    if abs(pos[0] + pos[2] - 2 * pos[1]) > 3.5:
        return None
    slab = down[y + 16 : y + 49, x - 14 : x + 15]
    strength = slab.mean()
    # A shaded vertical stroke may be narrow despite two crisp edges.
    # Require strong support on both arms and a continuous center column.
    if strength < 12 and (
        best < 40 or strength < 9 or (slab[:, 11:18] >= 40).mean(0).max() < 0.90
    ):
        return None
    x = x - 14 + center(slab.mean(0)) + 492
    y = 520 + pos[0] - (pos[2] - pos[0]) * 21 / 88
    x = x - (x - 640) * 0.00076 * 32 / (1 + 0.00076 * (y - 450))

    def flat(dx, py):
        z = 1 + 0.00076 * (py + 520 - 450)
        return (x + dx - 640) / z, (py + 520 - 450) / (0.78 * z)

    l, t = flat(21, pos[0])
    r, b = flat(109, pos[2])
    yaw = float(np.degrees(np.arctan2(b - t, r - l)))
    if abs(yaw) > 7:
        return None
    return PavementCorner(round(x), round(y), round(yaw, 2))


def centered(station, corner):
    return (
        corner is not None
        and abs(corner.x - (794 if station.double else 806)) <= 36
        and abs(corner.y - 647) <= 20
        and abs(corner.yaw) < 4.5
    )


def left_corner(frame):
    """The central rectangle lies on the left at the far end of a short leg."""
    return white_corner(cv2.flip(frame, 1))


def bank_pose(station, frame, yaw, corner=None):
    """Either the calibrated waterfall or a corroborated corner and upper foam."""
    mark = landmark(station, frame)
    if yaw is None or abs(yaw) > 5:
        return None
    if mark is not None:
        if station.double and abs(mark - 600) >= 40:
            # Foam can flicker across the 538/661 cutoff. A matching, shifted
            # corner takes precedence over a single in-range observation.
            if corner is None:
                corner = white_corner(frame)
            if (
                corner is not None
                and abs(corner.y - 647) <= 14
                and abs(corner.yaw - yaw) <= 1.6
                and abs(corner.x - 794) >= 56
                and abs((mark - 600) - 0.8 * (corner.x - 794)) <= 24
            ):
                return None
            if mark >= 640 and centered(station, left_corner(frame)):
                return None
        return mark
    if corner is None:
        corner = white_corner(frame)
    if not centered(station, corner) or abs(corner.yaw - yaw) > 2.5:
        return None
    # A gap in the near end of the vertical waterfall can be the avatar.
    # A white HUD fragment alone cannot establish a station.
    if station.double:
        roi = frame[193:305, 535:665]
    else:
        roi = frame[422:484, 280:545]
    h, s, v = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
    wet = (v > 137) & (((h >= 76) & (h <= 125) & (s < 186)) | (s < 58))
    if station.double:
        cols = np.flatnonzero(wet.mean(0) > 0.4)
        if len(cols) >= 7:
            return int(np.median(cols)) + 535
    else:
        rows = np.flatnonzero(wet.mean(1) > 0.32)
        if len(rows) >= 4:
            return int(np.median(rows)) + 422
    return None


@dataclass(frozen=True)
class Landing:
    leg: int
    generation: int
    time: float
    frame: Frame
    water: Frame | None
    yaw: float
    corner: PavementCorner | None
    mark: int

    def usable(self, route):
        return (
            self.leg == route.leg
            and self.generation == route.adapter.generation
            and 0 <= time.monotonic() - self.time < 0.32
            and abs(self.yaw) < 0.80
            and self.corner is not None
            and centered(route.station, self.corner)
            and abs(self.corner.yaw - self.yaw) < 1.7
            and not route.rt.stopped
            and route.adapter.foreground()
        )


# Signed base inputs. Apply the pond's horizontal calibration exactly once.
CAST_DX = {"1": -600, "2": 600, "3": -900}
PRE_MOVE_DELAY = 0.180
NUDGE_CENTER_PX = (
    12  # Reticle coordinates use the same 1280-wide reference as the servo.
)
NUDGE_SETTLE_S = (0.070, 0.050)


class SixDebug:
    """Select state transitions for the client's visible log, never whole frames."""

    def __init__(self, rt):
        self.rt = rt
        self.pond = ""
        self.timing = ""
        self.ring = None
        self.water_warning = None

    def show(self, message):
        if not self.rt.stopped:
            self.rt.log(f"[六池 Debug] {message}")

    def event(self, text):
        tag, _, rest = text.partition(" ")
        if tag not in {
            "verify",
            "verify_water_wait",
            "aim",
            "aim_down",
            "aim_up",
            "timing",
            "fish",
            "reticle_retry",
            "reel_scan",
            "next",
            "defer",
            "landing_preview",
            "reticle_reveal",
            "meal_resume",
            "meal_skipped",
            "cal_pool_begin",
            "cal_yaw",
            "cal_ring",
            "cal_aim",
            "cal_validate",
            "cal_pair",
            "cal_guide",
            "cal_pass",
            "cal_ring_failed",
        }:
            return
        if tag == "verify":
            # The nested PavementCorner repr has its own yaw, unrelated to the heading.
            rest = rest.partition(" corner=")[0]
        f = dict(re.findall(r"(\w+)=(\([^()]*\)|\S+)", rest))
        pond = f.get("pond", self.pond)
        if tag in ("verify", "verify_water_wait"):
            station = f.get("station", "")
            marker = "横向瀑布 y" if station.endswith("2") else "纵向水花 x"
            if tag == "verify_water_wait":
                now = time.monotonic()
                last = self.water_warning
                if last and last[0] == station and now - last[1] < 1.0:
                    return
                self.water_warning = (station, now)
                result = f"等待水面复核，左 {f.get('left')} 右 {f.get('right')}"
            else:
                result = (
                    "白线与岸边通过" if f.get("pose") == "edges" else "水面复核通过"
                )
            self.show(
                f"定位 {station} 朝向误差 {f.get('yaw')}°，{marker}={f.get('landmark')}，{result}"
            )
        elif tag == "landing_preview":
            self.show(
                f"{pond} 预扫鱼影 {f.get('count')} 条，可瞄准 {f.get('ready')} 条"
            )
        elif tag == "aim":
            self.pond = pond
            self.timing = ""
            self.show(f"{pond} 确认目标，开始瞄准，余鱼估计 {f.get('count')} 条")
        elif tag == "aim_down":
            self.pond = pond
        elif tag == "aim_up":
            hold = self.rt.aim_readout
            if hold is not None:
                self.show(f"{pond} 松杆 {f.get('hold_ms')}ms，{hold.summary()}")
        elif tag == "timing":
            labels = (
                ("to_check", "抛竿"),
                ("wait", "等咬钩"),
                ("reel_result", "收线"),
                ("total", "共"),
            )
            self.timing = " ".join(
                f"{label}{f[k]}s"
                for k, label in labels
                if k in f and (k != "to_check" or f.get("casts") == "1")
            )
        elif tag == "fish":
            status = next((s for s in rest.split() if "=" not in s), "")
            status = {"caught": "钓获", "cancelled": "取消", "escaped": "脱钩"}.get(
                status, status
            )
            reason = f.get("reason", "None")
            suffix = "" if reason == "None" else f" ({reason})"
            self.show(f"{pond} 目标({f.get('xy')}) {status}{suffix} {self.timing}")
            self.timing = ""
        elif tag == "reticle_retry":
            self.show(f"{pond} 连续 {f.get('misses')} 次找圈失败，下次取消预移")
        elif tag == "reticle_reveal":
            self.show(f"{pond} 重试，向右上方找圈 ({f.get('dx')},{f.get('dy')})")
        elif tag == "meal_skipped":
            self.show(f"未确认途中进食，已恢复跑动，用时 {f.get('seconds')} 秒")
        elif tag == "meal_resume":
            mode = {
                "direct": "直接确认",
                "animation": "动画后确认",
                "popup": "弹窗复查",
            }
            motion = "进食时保持跑动键" if f.get("paused") == "0" else "进食后恢复跑动"
            self.show(
                f"{motion}，{mode.get(f.get('mode'), '界面确认')}，用时 {f.get('seconds')} 秒"
            )
        elif tag == "reel_scan":
            self.show(
                f"{pond} 收线复扫，本池 {f.get('current')} 条，相邻池 {f.get('adjacent')} 条"
            )
        elif tag == "next":
            self.show(f"换位 {rest.split(' ')[0]}，右转 {f.get('right')}°")
        elif tag == "defer":
            self.show(f"{pond} 本圈跳过余鱼，原因 {f.get('reason')}")
        elif tag == "cal_pool_begin":
            self.ring = None
            self.pond = f"{f.get('pool')} 号池"
            self.show(f"{self.pond} 开始校准")
        elif tag == "cal_yaw":
            self.show(
                f"转向输入 {f.get('dx')}，实测 {f.get('degrees')}°，匹配度 {f.get('quality')}"
            )
        elif tag == "cal_ring":
            state = "idle" if f.get("idle") == "1" else f.get("state")
            if state != self.ring:
                self.ring = state
                label = {
                    "miss": "白虚线",
                    "hit": "白实线",
                    "red": "红圈",
                    "idle": "空闲界面",
                }.get(state, "未识别")
                self.show(
                    f"{pond} 落点{label} {f.get('xy') if state in ('hit', 'miss', 'red') else ''}".rstrip()
                )
        elif tag == "cal_aim":
            self.show(
                f"{pond} 第 {f.get('step')} 次，目标 {f.get('target')}，实测 {f.get('actual')}，背景位移 {f.get('bg')}"
            )
        elif tag == "cal_guide" and "dx" not in f:
            self.show(f"{pond} 未找到开阔水面")
        elif tag == "cal_guide":
            self.show(f"{pond} 引导落点 ({f.get('dx')},{f.get('dy')})")
        elif tag == "cal_validate":
            self.show(f"{pond} 复核误差 {f.get('error')}px，上限 {f.get('limit')}px")
        elif tag == "cal_pair":
            reason = "背景匹配失败" if f.get("reason") == "background" else "位移不可靠"
            self.show(f"{pond} 舍弃样本，{reason}")
        elif tag == "cal_pass":
            self.show(f"{pond} 校准通过，倍率 {f.get('scales')}")
        elif tag == "cal_ring_failed":
            self.show(f"{pond} 未获得稳定白圈")


class SixRuntime(PondRuntime):
    """Schedule one guarded pre-aim action at the start of a left-button hold."""

    retry_empty_capture = True
    aim_pulse = None
    aim_readout = None
    six_debug = None

    def capture(self, *, stop_on_bad_frame=True):
        frame = super().capture(stop_on_bad_frame=stop_on_bad_frame)
        hold = self.aim_readout
        if hold is not None and hold.check_nudge is not None:
            # Resolve a delayed nudge BEFORE the engine sees the frame. Fish,
            # reticle, camera tracking and learning must all use the same image.
            check, hold.check_nudge = hold.check_nudge, None
            return check(frame, hold)
        return frame

    def log(self, text, *, detail=False, **kwargs):
        if detail and self.six_debug is not None:
            if self.aim_readout is not None and "上移落点显露" in text:
                self.aim_readout.reveal = True
            if "检测到咬钩图标" in text and "收线" in text:
                self.six_debug.show(f"{self.six_debug.pond} {text}")
        super().log(text, detail=detail, **kwargs)

    def sleep(self, seconds):
        pulse, self.aim_pulse = self.aim_pulse, None
        if pulse is None:
            return super().sleep(seconds)
        started = time.monotonic()
        # Clear the one-shot callback before it waits for the rod to become active.
        pulse()
        super().sleep(max(0.0, seconds - (time.monotonic() - started)))


class PoolTwoTrace:
    """Debug evidence for the first hold only, even when the engine retries internally."""

    def __init__(self, pond, target):
        self.pond = pond
        self.target = (round(target.cx), round(target.cy))
        self.hold = None
        self.before = self.first = self.last = None
        self.first_ring = self.last_ring = self.pair = None
        self.fish = self.target
        self.first_fish = None
        self.paired_count = 0

    @staticmethod
    def ring(ret):
        return f"{ret.state}@{ret.cx},{ret.cy}" if ret is not None else "unknown"

    def observe_ring(self, frame, ret):
        if self.first is None:
            self.first, self.first_ring = frame, ret
        self.last, self.last_ring = frame, ret

    def scan(self, frame, fishes):
        if (
            frame is not self.last
            or self.last_ring is None
            or not isinstance(fishes, (tuple, list))
        ):
            return
        x, y = self.fish
        near = [
            (round(f.cx), round(f.cy))
            for f in fishes
            if (f.cx - x) ** 2 + (f.cy - y) ** 2 <= 120**2
        ]
        if len(near) != 1:
            return
        self.fish = near[0]
        self.paired_count += 1
        if self.first_fish is None:
            self.first_fish = self.fish
        # Only report the displacement for matched fish and ring in the SAME frame.
        self.pair = (self.last_ring.cx - self.fish[0], self.last_ring.cy - self.fish[1])

    def finish(self, session, result, casts):
        if result.status == "caught" and casts == 1:
            return
        if session.rt.stopped or self.hold is None:
            return
        pre = None
        if self.before is not None:
            from obsyc.agent.coastal.reticle_detector import detect_runtime_reticle

            # Read a frame already captured before the nudge, off the aim path.
            try:
                detector = getattr(session, "_trace_vision", None)
                if detector is None:
                    detector = session._trace_vision = lake.CoastalVision()
                pre = detect_runtime_reticle(detector, session.rt, self.before)
            except (TaskStopped, FocusLost, GameWindowClosed):
                raise
            except (OSError, RuntimeError, cv2.error):
                pre = None
        x, y = self.target
        motion = "unknown"
        if self.first_fish is not None and self.paired_count > 1:
            motion = f"{self.fish[0] - self.first_fish[0]},{self.fish[1] - self.first_fish[1]}"
        gap = "unknown" if self.pair is None else f"{self.pair[0]},{self.pair[1]}"
        session.route.event(
            f"pool2_trace pond={self.pond} target={x},{y} zone={'divider' if x < 750 else 'middle' if x < 900 else 'outer'} "
            f"status={result.status} reason={result.cancel_reason} casts={casts} dx={self.hold.dx} "
            f"before={self.ring(pre)} first={self.ring(self.first_ring)} last={self.ring(self.last_ring)} "
            f"fish_screen_delta={motion} last_paired_error={gap}"
        )
        if session.route.saver is not None:
            session.route.save_pool_two(self)


class AimReadout:
    """One left-button hold, including an internal recast with a new starting view."""

    def __init__(self):
        self.missing = 0
        self.first = None
        self.last = None
        self.reveal = False
        self.dx = 0
        self.nudge_ms = None
        self.nudge_skipped = False
        self.check_nudge = None
        self.probe = None
        self.response = ""

    def summary(self):
        move = ("右" if self.dx > 0 else "左") + str(abs(self.dx)) if self.dx else "无"
        if self.nudge_skipped:
            move = "跳过（未确认瞄准）"
        elif self.nudge_ms is not None:
            move += f"（按下后{self.nudge_ms}ms）"
        parts = [f"预移{move}"]
        if self.response:
            parts.append(self.response)
        if self.missing:
            parts.append(f"起始未识别{self.missing}次")
        if self.reveal:
            parts.append("触发上移找圈")
        parts.append(self.first or "未找到落点")
        if self.last != self.first:
            parts.append(self.last or "末次未识别")
        return " → ".join(parts)


class SixCastVision:
    """Keep normal detections authoritative. Check clipped red arcs only at startup."""

    def __init__(self, native, fishing, rt):
        self.native = native
        self.fishing = fishing
        self.rt = rt

    def __getattr__(self, name):
        return getattr(self.native, name)

    def detect_cast_reticle(self, bgr, **kwargs):
        hold = getattr(self.rt, "aim_readout", None)
        if hold is None:
            return self.native.detect_cast_reticle(bgr, **kwargs)
        probe, hold.probe = hold.probe, None
        if probe is not None and probe[0] is bgr and kwargs.get("hint_xy") is None:
            ret = probe[1]
        else:
            ret = self.native.detect_cast_reticle(bgr, **kwargs)
        partial = False
        if ret is None and hold.first is None:
            if (
                hold.missing < 2
                and kwargs.get("horizontal_scale", 1.0) >= 0.999
                and not fv.is_idle_hud(self.fishing, bgr)
            ):
                from obsyc.agent.action.pond_calibration import partial_red_reticle

                ret = partial_red_reticle(bgr, float(kwargs.get("vertical_scale", 1.0)))
                partial = ret is not None
            if ret is None:
                hold.missing += 1
        trace = getattr(self.rt, "pool_two_trace", None)
        if isinstance(trace, PoolTwoTrace) and trace.hold is hold:
            trace.observe_ring(bgr, ret)
        if ret is None:
            hold.last = None
        else:
            # The partial-red fallback can succeed after an empty native probe.
            # No response check is allowed once the ordinary servo takes over.
            hold.check_nudge = None
            label = {"miss": "白虚线", "hit": "白实线", "red": "红圈"}.get(
                ret.state, ret.state
            )
            hold.last = f"{'补识别' if partial else ''}{label}({ret.cx},{ret.cy})"
            if hold.first is None:
                hold.first = hold.last
        return ret


class CastInputs:
    """Share the real foreground adapter. Only the stock pre-aim reset spares W and Shift."""

    def __init__(self, route, pond=None):
        self.pond = pond
        self.prime = False
        self.pre_move = True
        self.retry_vision = None
        self.cast_vision = None
        self.route = route
        self.real = route.adapter
        self.aim_reset = False
        self.aim_start = None
        self.scan_calls = 0
        self.scan_seconds = 0.0

    def __getattr__(self, name):
        return getattr(self.real, name)

    def begin_aim(self, detector):
        # beta.2 calls wrap_aim_scan before each aim, including internal recasts.
        self.aim_reset = True
        self.scan_seconds = 0.0
        self.scan_calls = 0

        def timed_scan(*args, **kwargs):
            start = perf_counter()
            try:
                fishes = detector(*args, **kwargs)
                trace = getattr(self.route.rt, "pool_two_trace", None)
                if (
                    isinstance(trace, PoolTwoTrace)
                    and args
                    and trace.hold is self.route.rt.aim_readout
                ):
                    trace.scan(args[0], fishes)
                return fishes
            finally:
                self.scan_seconds += perf_counter() - start
                self.scan_calls += 1

        return timed_scan

    def mouse_down(self, button=0, **kwargs):
        result = self.real.mouse_down(button, **kwargs)
        if button == 0 and self.prime:
            self.prime = False
            now = time.monotonic()
            since = getattr(self.route, "wait_origin", None)
            gap = round((now - since[1]) * 1000) if since else -1
            reason = since[0] if since else "retry"
            self.route.wait_origin = None
            self.aim_start = (now, since)
            self.route.rt.aim_readout = AimReadout()
            trace = getattr(self.route.rt, "pool_two_trace", None)
            if isinstance(trace, PoolTwoTrace) and trace.hold is None:
                trace.hold = self.route.rt.aim_readout
            latency = getattr(self.route, "aim_latency", None)
            self.route.aim_latency = None
            detail = ""
            if latency is not None:
                hud_ms, confirm_ms, stamp = latency
                detail = f" hud_ms={hud_ms} confirm_ms={confirm_ms} setup_ms={round((perf_counter() - stamp) * 1000)}"
            self.route.event(
                f"aim_down pond={self.pond} since={reason} gap_ms={gap}{detail}"
            )
            dx = CAST_DX[self.pond[1]] if self.pond and self.pre_move else 0
            if dx:
                dx = round(dx * self.device_scale(0))
                self.route.rt.aim_pulse = lambda: self.move_reticle(dx)
            elif self.retry_vision is not None:
                self.route.rt.aim_pulse = self.retry_ring
        return result

    def release_mouse(self, button):
        if button == 0:
            self.route.rt.aim_pulse = None
        result = self.real.release_mouse(button)
        if button == 0 and self.aim_start is not None:
            down, origin = self.aim_start
            self.aim_start = None
            now = time.monotonic()
            total = round((now - origin[1]) * 1000) if origin else -1
            self.route.event(
                f"aim_up pond={self.pond} hold_ms={round((now - down) * 1000)} total_ms={total}"
                f" scans={self.scan_calls} scan_ms={round(self.scan_seconds * 1000)}"
            )
        if button == 0:
            self.route.rt.aim_readout = None
        return result

    def device_scale(self, axis):
        scales = getattr(self.route, "device_scales", {})
        if self.pond and isinstance(scales, dict) and self.pond[1] in scales:
            return scales[self.pond[1]][axis]
        return getattr(self.route, ("device_x", "device_y")[axis], 1.0)

    def retry_ring(self):
        """After a missing ring, let the HUD settle before another input."""
        from obsyc.agent import fishing_vision as fv
        from obsyc.agent.coastal.reticle_detector import detect_runtime_reticle

        r = self.route
        if self.retry_vision is None:
            return
        vision, cv, failures = self.retry_vision
        r.rt.sleep(
            0.315
        )  # Preserve the original retry wait, including the old 95 ms startup.
        r.check_motion()
        if 0 not in self.real.buttons:
            return
        frame = r.capture()
        r.check_motion()
        ret = detect_runtime_reticle(cv, r.rt, frame)
        idle = fv.is_idle_hud(vision, frame)
        r.event(
            f"reticle_check pond={self.pond} attempt={failures + 1} idle={int(idle)} ring={getattr(ret, 'state', None)}"
        )
        if ret is not None or idle or 0 not in self.real.buttons:
            return
        if r.params.get("six_debug"):
            try:
                masked, _ = diagnostic_image(frame, full_frame=True)
                ok, encoded = cv2.imencode(".png", masked)
                if not ok:
                    raise OSError("诊断图编码失败")
                data = encoded.tobytes()
                (r.folder / f"ring_{self.pond}_{min(failures, 2)}.png").write_bytes(
                    data
                )
            except (cv2.error, ValueError, OSError) as exc:
                r.event(f"ring_snapshot_error {type(exc).__name__}")
        if failures < 2:
            return
        # The ordinary engine has already tried vertical recovery on both
        # previous casts. Check a new frame before shifting into pool 2.
        r.rt.sleep(0.09)
        r.check_motion()
        fresh = r.capture()
        if (
            fresh is frame
            or fv.is_idle_hud(vision, fresh)
            or detect_runtime_reticle(cv, r.rt, fresh) is not None
        ):
            return
        r.check_motion()
        if 0 not in self.real.buttons:
            return
        dx = min(840, round(470 * self.device_scale(0)))
        dy = -min(260, round(185 * self.device_scale(1)))
        if not r.rt.move_camera(dx, dy):
            raise Lost("二池落点显露失败")
        r.event(f"reticle_reveal pond={self.pond} dx={dx} dy={dy}")
        r.rt.sleep(0.13)

    def check_nudge(self, frame, hold):
        """Only resample a centered start. Never repeat a possibly delayed input."""
        from obsyc.agent.coastal.reticle_detector import detect_runtime_reticle

        r = self.route
        start = self.aim_start
        if self.cast_vision is None:
            raise Lost("复查预移时缺少瞄准识别器")
        samples = []
        began = time.monotonic()
        for i in range(len(NUDGE_SETTLE_S) + 1):
            r.check_motion()
            if (
                start is None
                or self.aim_start is not start
                or r.rt.aim_readout is not hold
                or 0 not in self.real.buttons
            ):
                raise Lost("复查预移时按杆状态已改变")
            ret = detect_runtime_reticle(self.cast_vision.native, r.rt, frame)
            samples.append(PoolTwoTrace.ring(ret))
            if ret is None:
                state = "missing"
                # The native loop already waits on a missing first frame.
                if i == 0:
                    if not hold.missing:
                        hold.check_nudge = self.check_nudge
                    break
            elif ret.state == "hit":
                state = "hit"
                break
            elif abs(ret.cx - 640) > NUDGE_CENTER_PX:
                state = "moved" if (ret.cx - 640) * hold.dx > 0 else "opposite"
                break
            else:
                state = "center"
            if i == len(NUDGE_SETTLE_S):
                break
            r.rt.sleep(NUDGE_SETTLE_S[i])
            r.check_motion()
            frame = r.rt.capture()
        hold.probe = (frame, ret)
        if len(samples) > 1:
            ms = round((time.monotonic() - began) * 1000)
            result = {
                "center": "仍在中央",
                "moved": "已移开",
                "hit": "已命中",
                "opposite": "方向相反",
                "missing": "未见圈",
            }
            hold.response = f"中央复查{ms}ms，{result[state]}"
            r.event(
                f"cast_nudge_check pond={self.pond} dx={hold.dx} status={state} "
                f"ms={ms} rings={'/'.join(samples)}"
            )
        return frame

    def move_reticle(self, dx):
        """Do not pan the camera while the rod is still switching to aim mode."""
        r = self.route
        start = self.aim_start
        if start is None or self.pond is None:
            return
        hold = r.rt.aim_readout
        vision = r.fishing_vision
        for attempt in range(2):
            # The engine may have spent some of its initial wait preparing the fish scan.
            wait = (
                0.055
                if attempt
                else max(0.0, PRE_MOVE_DELAY - (time.monotonic() - start[0]))
            )
            r.rt.sleep(wait)
            r.check_motion()
            if self.aim_start is not start or 0 not in self.real.buttons:
                return
            if vision is None or not vision.rod_action_ready:
                break
            frame = r.rt.capture()
            if fv.is_cast_line_active(vision, frame):
                r.check_motion()
                if self.aim_start is not start or 0 not in self.real.buttons:
                    return
                elapsed = round((time.monotonic() - start[0]) * 1000)
                if not r.rt.move_camera(dx, 0):
                    raise Lost("抛竿预移失败")
                if hold is not None:
                    hold.dx = dx
                    hold.nudge_ms = elapsed
                    if isinstance(self.cast_vision, SixCastVision):
                        hold.check_nudge = self.check_nudge
                    trace = getattr(r.rt, "pool_two_trace", None)
                    if isinstance(trace, PoolTwoTrace) and trace.hold is hold:
                        trace.before = frame
                r.event(
                    f"cast_nudge pond={self.pond} dx={dx} held=1 delay_ms={elapsed}"
                )
                # Let the next reticle scan see the response to this input.
                r.rt.sleep(0.05)
                return
        if hold is not None:
            hold.nudge_skipped = True
        r.event(f"cast_nudge_skip pond={self.pond} reason=aim_unconfirmed")

    def release(self):
        self.route.rt.aim_readout = None
        self.aim_start = None
        reset, self.aim_reset = self.aim_reset, False
        self.prime = False
        self.route.rt.aim_pulse = None
        r = self.route
        if (
            not reset
            or r.hold_generation is None
            or r.rt.stopped
            or not self.real.foreground()
            or self.real.generation != r.hold_generation
        ):
            self.real.release()
            return
        for key in self.real.held - r.movement:
            self.real.release_key(key)
        for button in tuple(self.real.buttons):
            self.real.release_mouse(button)
        self.real.bg_left_up()
        r.keep_running()
        self.prime = True


class UnclearWater(Lost):
    """Only a failed water/pose observation can be retried as a visual dropout."""


class SixReel:
    """Read already-captured frames during the catch animation. No nested capture."""

    # v1.0, 129 successful reels: 4.38 s median, fastest 4.30 s.
    # This clock schedules inference only. It never releases a key, assumes a
    # catch or drives a camera turn.
    REEL_MEDIAN = 4.38
    PREVIEW_AT = REEL_MEDIAN - 0.58
    PREVIEW_LAST = REEL_MEDIAN - 0.28
    # The catch toast appears before the game consistently accepts camera
    # input. Keep scanning frames during the zoom instead of sleeping.
    TURN_AFTER_TOAST = 0.25

    def __init__(self, session):
        self.s = session
        self.r = session.route
        self.pond = session.pond
        self.leg = self.r.leg
        self.generation = session.adapter.generation
        self.twin = self.r.station.ponds[1] if self.pond.endswith("3") else None
        self.landed = None
        self.last_turn_frame = None
        self.previous = None
        self.next_scan = 0.0
        self.next_preview = 0.0
        self.preview_count = 0
        self.clear_count = 0
        self.more = False
        self.twin_seen = False
        self.visible_after = None
        self.next_pond = None
        self.depart = False
        self.sent = 0
        self.goal = 0
        self.last_send = 0.0
        self.finished = False

    def can_continue_after_result(self):
        s, r = self.s, self.r
        return (
            not s.rt.stopped
            and r.leg == self.leg
            and s.adapter.generation == self.generation
            and s.adapter.foreground()
            and not s.stop.check(s.count.catches)
            and not s.stop.timed_stop()
        )

    def can_continue(self):
        s, r = self.s, self.r
        limit = s.stop.policy.effective_target_catches
        return (
            not s.rt.stopped
            and r.leg == self.leg
            and s.adapter.generation == self.generation
            and s.adapter.foreground()
            and not s.stop.timed_stop()
            and not (limit and s.count.catches + 1 >= limit)
        )

    def apply_cap(self, reason):
        # During the animation this is a prediction. Only cast() commits
        # the handoff, and only after the engine reports a successful catch.
        self.more = False
        self.visible_after = 0
        if self.twin and reason != "side":
            self.next_pond = self.twin
        else:
            self.next_pond = None
            self.depart = True
            self.goal = round(90 * self.r.ppd)
        self.r.event(
            f"reel_limit pond={self.pond} reason={reason} next={self.next_pond or 'right'}"
        )

    def scan(self, frame):
        """Count both ponds on the same water mask, including temporarily skipped fish."""
        s = self.s
        if not s.view_ok(frame):
            return None
        seg = s.segment(frame)
        if seg is None:
            return None
        water = seg.water_mask
        coverage = water_fractions(water, self.r.station)
        if not pond_water_ok(frame, self.r.station, self.pond, coverage, reel=True):
            return None
        hits = PondFishing.detect(s, frame, water)
        hits = [*hits, *marginal(frame, water, hits, fixed_pond=True)]
        current = sum(belongs(self.pond, d) for d in hits)
        twin = sum(belongs(self.twin, d) for d in hits) if self.twin else 0
        self.r.event(f"reel_scan pond={self.pond} current={current} adjacent={twin}")
        return current, twin

    def preview(self, frame):
        s = self.s
        # Scan while the animation is still playing. Once Tab returns,
        # both confirmation frames must remain free of detector inference.
        if self.depart or not s.view_ok(frame):
            return
        selected = self.next_pond or self.pond
        old_pond, old_skip = s.pond, s.skip
        try:
            if selected != old_pond:
                s.pond = selected
                s.skip = []
            s.cache_scan(selected, frame, "reel_preview")
            if self.next_pond and s.cached and s.cached[2]:
                points = [(round(d.cx), round(d.cy)) for d in s.cached[2]]
                self.r.event(f"transfer_targets pond={selected} xy={points}")
        finally:
            s.pond, s.skip = old_pond, old_skip

    def blocked(self, frame):
        return (
            fv.is_friend_catch_toast(frame)
            or fv.has_fishing_blocking_popup_cue(frame)
            or self.s.dialog.detect(frame) is not None
            or self.s.fv.detect_red_line(frame) is not None
        )

    def __call__(self, frame):
        s, r = self.s, self.r
        if self.finished or frame is None or s.fv.hooked_at is None:
            return
        now = time.monotonic()
        if now - s.fv.hooked_at < 1.05 or not self.can_continue():
            return
        if fv.is_idle_hud(s.fv, frame):
            self.finished = True
            return
        if 0 not in s.adapter.buttons:
            return
        if self.more or self.next_pond:
            elapsed = now - s.fv.hooked_at
            if (
                self.preview_count < 2
                and now >= self.next_preview
                and elapsed <= self.PREVIEW_LAST
                and self.landed is not None
                and now - self.landed < 3.0
                and not self.blocked(frame)
            ):
                self.preview_count += 1
                self.next_preview = now + 0.16
                previous = s.cached
                self.preview(frame)
                ready = bool(
                    s.cached
                    and s.cached is not previous
                    and s.cached[0] == (self.next_pond or self.pond)
                    and s.observed_frame is frame
                    and s.cached[2]
                )
                r.event(
                    f"reel_window pond={self.next_pond or self.pond} since_hook={elapsed:.3f} attempt={self.preview_count} ready={int(ready)}"
                )
                if ready:
                    # Keep the idle-frame guard active but skip any further work.
                    self.next_preview = float("inf")
            return
        if self.landed is None:
            if fv.score_catch_toast_frame(frame) <= 0 or fv.is_friend_catch_toast(
                frame
            ):
                return
            # A freshly lifted fish and zooming camera can still be visible.
            self.landed = now
            self.last_turn_frame = frame
            self.next_scan = now + 0.15
            self.next_preview = max(now + 0.15, s.fv.hooked_at + self.PREVIEW_AT)
            return
        if frame is self.last_turn_frame or (not self.depart and now < self.next_scan):
            return
        if self.blocked(frame):
            self.clear_count = 0
            return
        # A personal catch toast plus a known capacity can replace both
        # empty-water scans. Never send inputs on an unconfirmed result.
        if not self.depart and (reason := s.limit_reason(pending=1)):
            self.apply_cap(reason)
            if self.next_pond:
                return
        if not self.depart:
            self.next_scan = now + 0.13
            sample = frame[110:515:8, 200:1100:8]
            if self.previous is not None and np.array_equal(sample, self.previous):
                return
            self.previous = sample.copy()
            result = self.scan(frame)
            if result is None:
                self.clear_count = 0
                return
            count, twin = result
            if count or self.clear_count:
                self.visible_after = count
            if count or s.remaining > 1:
                self.clear_count = 0
                # In a one-fish middle pond the lifted shadow sometimes
                # persists briefly. Do not let that one frame latch "more"
                # for the entire animation. Two distinct clear scans are
                # still required before sending any camera input.
                if (
                    count == 1
                    and self.pond.endswith("2")
                    and s.remaining == 1
                    and now - self.landed < 1.02
                    and now - s.fv.hooked_at < 3.2
                ):
                    self.next_scan = max(now + 0.28, self.landed + 0.62)
                    r.event(f"reel_recheck pond={self.pond} reason=single_shadow")
                    return
                self.more = True
                return
            self.twin_seen |= bool(twin)
            self.clear_count += 1
            if self.clear_count < 2:
                return
            if self.twin_seen:
                self.next_pond = self.twin
                r.event(f"reel_next {self.pond}->{self.next_pond}")
                return
            self.depart = True
            self.goal = round(90 * r.ppd)
        if (
            now - self.landed < self.TURN_AFTER_TOAST
            or self.sent == self.goal
            or not self.can_continue()
            or 0 not in s.adapter.buttons
        ):
            return
        # One native input per fresh frame. A pair of chunks just 20 ms
        # apart could lose an entire 14–28 degrees during the catch animation.
        dx = min(TURN_CHUNK, self.goal - self.sent)
        self.last_turn_frame = frame
        r.burst(dx)
        self.sent += dx
        self.last_send = time.monotonic()
        r.event(
            f"reel_right pond={self.pond} dx={dx} sent={self.sent}/{self.goal} "
            f"since_toast={now - self.landed:.3f}"
        )
        if self.sent == self.goal:
            self.finished = True


# Long-run, per-pool gains with independent device calibration.
FLICK_SEEDS = {
    n: RESOURCE / "model" / "six_pond" / f"flick_v16_pool{n}_1280x720.json"
    for n in "123"
}


def seed_model(key, number):
    if key != ("pond", 1280, 720):
        return None
    reference = FlickCalibration(key)
    reference.path = FLICK_SEEDS[number]
    model = reference.load()
    if model is None:
        return None
    return model


class ReleaseMotion(PondMotion):
    """Predict a moving target once, in camera-compensated coordinates.

    The native pond servo consumes 'ahead' for the opening push and the
    solid-ring recheck. It clips the projected path against real water.
    Keep raw centroids for identity and for the native learning pipeline.
    """

    tail_event = None

    def carry(self, velocity, swimming_s, dt, max_lead):
        if max_lead <= 28:
            self.ahead = (0.0, 0.0)
            self.pre_hold_velocity = None
            return
        super().carry(velocity, swimming_s, dt, min(max_lead, 30.0))

    def advance(
        self,
        trial,
        origin,
        current,
        dt,
        *,
        min_speed,
        max_lead,
        patrol_velocity=None,
        opening=False,
    ):
        # Patrol handoff can also call advance directly after observe.
        super().advance(
            trial,
            origin,
            current,
            dt,
            min_speed=min_speed,
            max_lead=0.0 if max_lead <= 28 else min(max_lead, 30.0),
            patrol_velocity=patrol_velocity,
            opening=opening,
        )

    def observe(self, trial, obs, shift, *, min_speed, max_lead):
        previous = self.last
        old_velocity = self.velocity or self.pre_hold_velocity
        super().observe(trial, obs, shift, min_speed=min_speed, max_lead=max_lead)
        # Obsyc's pond detector offers a larger bound only with a water mask.
        # Do not extrapolate an obscured target or an unobserved shore.
        if max_lead <= 28 or self.last is None:
            self.ahead = (0.0, 0.0)
            return
        if (
            previous is None
            or obs.reticle_state != "hit"
            or not self.velocity
            or self.ahead == (0.0, 0.0)
            or previous.track_epoch != obs.track_epoch
            or previous.frame_id + 1 != obs.frame_id
        ):
            return
        dt = obs.captured_at - previous.captured_at
        if not 0.04 <= dt <= 0.60:
            self.ahead = (0.0, 0.0)
            return
        dx = obs.fish_xy[0] - previous.fish_xy[0] - shift[0]
        dy = obs.fish_xy[1] - previous.fish_xy[1] - shift[1]
        distance = math.hypot(dx, dy)
        if distance < max(4.0, min_speed * dt):
            self.ahead = (0.0, 0.0)
            return
        ux, uy = dx / distance, dy / distance
        if old_velocity is not None:
            prior = math.hypot(*old_velocity)
            if prior and (old_velocity[0] * ux + old_velocity[1] * uy) < 0.70 * prior:
                self.ahead = (0.0, 0.0)
                return
        # Positive along-track error means the ring is behind the fish.
        # Approaching, lateral or nearly centred hits keep native handling.
        ex = obs.fish_xy[0] - obs.reticle_xy[0]
        ey = obs.fish_xy[1] - obs.reticle_xy[1]
        behind = ex * ux + ey * uy
        if behind < 10.0 or behind < 0.55 * math.hypot(ex, ey):
            return
        speed = distance / dt
        stable = old_velocity is not None
        horizon = min(0.38, max(0.22, dt + 0.10)) if stable else 0.20
        # Replace, never stack, the native forecast. With only one measured
        # interval or a near turn, use less lead and require a live recheck.
        length = min(
            30.0 if stable else 18.0,
            max_lead,
            max(math.hypot(*self.ahead), speed * horizon),
        )
        self.ahead = (ux * length, uy * length)
        self.tail_event = (behind, speed, length, stable)


class PoolTracker(lake.CoastalAdaptiveTracker):
    """One native flick learner per pool number; the A/B views are symmetric."""

    def __init__(self, number, event):
        super().__init__()
        self.number = number
        self.event = event

    def begin_flick(self, runtime, mode, *, pond_motion=None):
        viewport = getattr(runtime, "frame_viewport", None)
        if viewport is not None and mode == "pond":
            key = (mode, *viewport.content_size)
            if (
                not isinstance(self._flick_cache, FlickCalibration)
                or self._flick_cache.key != key
            ):
                from obsyc.agent.action.pond_calibration import open_model

                cache, model, source = open_model(key, self.number, seed_model)
                # Prebind a real FlickCalibration so native begin/finish keep
                # all their trial, quality, resolution and write safeguards.
                self._flick_cache = cache
                self._flick_mode = mode
                self._flick_model = model
                self.reset_reticle_gain()
                snap = self._flick_model.snapshot()
                self.event(
                    f"flick_profile pool={self.number} source={source} file={cache.path.name} gain_x={snap.gain(0):.4f} gain_y_center={snap.gain(1):.4f}"
                )
        super().begin_flick(runtime, mode, pond_motion=pond_motion)
        if (
            pond_motion
            and isinstance(self._flick_trial, FlickTrial)
            and self._flick_trial.pond_motion
        ):
            self._flick_trial.pond_motion = ReleaseMotion(
                device=self._flick_trial.pond_motion.device
            )

    def finish_flick(self, runtime, result, **kwargs):
        motion = getattr(self._flick_trial, "pond_motion", None)
        if isinstance(motion, ReleaseMotion) and motion.tail_event:
            gap, speed, lead, stable = motion.tail_event
            # Residual motion is not a mouse gain error.
            self.mark_cast_dirty("鱼影向前游动，跳过本竿倍率更新")
            self.event(
                f"tail_check pool={self.number} behind_px={gap:.1f} speed={speed:.1f} proposed_px={lead:.1f} stable={int(stable)} result={result.status}"
            )
        before = tuple(a.accepted_casts for a in self._flick_model.axes)
        super().finish_flick(runtime, result, **kwargs)
        after = tuple(a.accepted_casts for a in self._flick_model.axes)
        if before != after:
            model = self._flick_model
            x, y = (1 / axis.predict(0)[0] for axis in model.axes)
            self.event(
                f"flick_update pool={self.number} gain_x={x:.4f} gain_y_center={y:.4f} samples={after}"
            )


class SixFishing(PairFishing):
    stats_mode = "six_ponds"
    patrol_name = "six_ponds"
    label = "双排六池钓鱼"
    live_counts = True
    fixed_pond = True
    water_error = UnclearWater
    water_segmenter = staticmethod(six_water_segmenter)

    def __init__(self, route, task_id):
        super().__init__(route, task_id)
        self.cv = SixCastVision(self.cv, self.fv, self.rt)
        self.per_visit = 0
        self.pool_trackers = {}
        # Map existing six-pond queues to the same strategy as new queues.
        if self.strategy.key in ("flick_cast", "predictive_flick"):
            self.strategy = lake.resolve_inland_cast_strategy("predictive_flick")
            self.pool_trackers = {
                n: PoolTracker(n, lambda msg: self.route.event(msg)) for n in "123"
            }
        self.motion_key = None
        for tracker in self.pool_trackers.values():
            tracker.start_pond_patrol()
        self.verified_empty = None
        self.food_hud_retry_at = None
        self.stamina = StaminaService(
            self.rt, self.food, auto_eat=self.auto_eat, metrics=self.count.eat_metrics
        )
        self.food_watch = (
            self.stamina if self.auto_eat and route.params.get("travel_food", True) else None
        )
        self.pond = None
        self.visit_start = 0
        self.side_start = 0
        self.side_key = None
        self.visit_pond = None
        self.visit_leg = None
        self.transfer = None
        self.live_preview = None
        self.last_progress = None
        self.seen = 0
        self.handoff = None
        self.look = True
        self.supports_fast_bite = hasattr(lake, "BiteSessionStats") and hasattr(
            self.count, "bite_stats"
        )
        self.fast_bite = (
            self.supports_fast_bite and route.params.get("fast_bite", True) is True
        )
        if self.supports_fast_bite:
            self.count.bite_stats.fast = self.fast_bite

    def run_session(self):
        recovery = SixRecovery(self)
        if self.pool_trackers:
            self.route.event("pond_motion pools=1,2,3 strategy=predictive_flick")
            self.rt.log("1、2、3 号池均使用预判快瞄，各池独立学习。")
        self.route.event(f"travel_food enabled={int(bool(self.food_watch))} below={PORTABLE_LOW_THRESHOLD}")
        self.route.event(
            f"bite_mode fast={int(self.fast_bite)} supported={int(self.supports_fast_bite)}"
        )
        self.rt.log(
            "咬钩识别采用浮漂附近优先，定期复核原范围。"
            if self.fast_bite
            else "咬钩识别采用原范围。"
        )
        try:
            return recovery.run()
        finally:
            if self.supports_fast_bite:
                summary = self.count.bite_stats.to_telemetry()
                if summary:
                    self.route.event(
                        "bite_perf " + json.dumps(summary, ensure_ascii=False)
                    )

    def retry_hidden_food_hud(self, checkpoint: tuple[int, int]) -> bool:
        # No movement or recast from a stale target. Re-enter visit() only once
        # per catch, with fresh idle images and the same stamina/backoff history.
        if self.food_hud_retry_at == self.count.catches:
            return False
        recovery = self.route.recovery
        if recovery is None or self.route.pending_right is not None:
            return False
        if not self.stamina.may_recheck_hidden_slot(checkpoint):
            return False
        self.food_hud_retry_at = self.count.catches
        self.adapter.release()
        recovery.guard()
        self.forget_target()
        self.skip.clear()
        previous = None
        for _ in range(2):
            self.rt.sleep(0.25)
            recovery.guard()
            frame = self.rt.capture()
            recovery.guard()
            if (
                frame is previous
                or not recovery.clear_view(frame)
                or self.dialog.detect(frame) is not None
                or not self.stamina.can_recheck_tool(frame)
            ):
                return False
            previous = frame
        recovery.guard()
        self.count.stop_reason = self.count.telemetry_stop_reason = ""
        self.count.eat_metrics.failure = None
        self.count.eat_metrics.timed_out = False
        self.route.event("food_hud_recheck")
        self.rt.log("快捷栏曾不可见，尚未发出进食键。已确认鱼竿空闲，原地复查一次。")
        return True

    def check_hud(self):
        began = perf_counter()
        frame = super().check_hud()
        if self.rt.stopped or self.stop.timed_stop() is not None:
            return frame
        if getattr(self, "rod_check_due", False):
            self.rod_check_due = False
            self.route.check_motion()
            if (
                not self.adapter.buttons
                and fv.is_idle_hud(self.fv, frame)
                and not self.fv.is_fishing_rod_equipped(frame)
            ):
                self.route.event(f"reticle_equip pond={self.pond}")
                self.equip()
                frame = super().check_hud()
        self.hud_ms = round((perf_counter() - began) * 1000)
        # Eating and popup handlers are allowed to release movement.
        # Restore it only after the original HUD check has succeeded.
        if self.route.hold_generation is not None:
            self.route.keep_running()
        return frame

    def begin_visit(self, pond):
        # One side is the double station plus the following single station.
        # Leg is monotonic, including on resume from a single station.
        key = (pond[0], self.route.leg - int(pond.endswith("1")))
        if key != self.side_key:
            self.side_key = key
            self.side_start = self.count.catches
        if (
            getattr(self, "visit_leg", None) != self.route.leg
            or self.visit_pond != pond
        ):
            self.visit_start = self.count.catches
        self.visit_leg = self.route.leg
        self.visit_pond = self.pond = pond

    def limit_reason(self, pending=0):
        if self.side_key is None:
            return None
        if self.count.catches - self.side_start + pending >= 4:
            return "side"
        if self.count.catches - self.visit_start + pending >= 2:
            return "pond"
        return None

    def room(self):
        if self.side_key is None:
            return 2
        # The transient preview of pond 2 belongs to the next visit.
        caught = (
            self.count.catches - self.visit_start if self.pond == self.visit_pond else 0
        )
        return max(0, min(2 - caught, 4 - (self.count.catches - self.side_start)))

    def report_school(self, remaining):
        # Count actual successes in this visit, never attempts or hints. An
        # updated visual count can correct an earlier miss or a new spawn.
        caught = self.count.catches - self.visit_start
        remaining = min(self.room(), max(0, int(remaining)))
        state = (self.pond, caught, remaining)
        if self.last_progress == state:
            return
        self.last_progress = state
        total = caught + remaining
        self.route.event(
            f"school pond={self.pond} total={total} caught={caught} remaining={remaining}"
        )
        self.rt.log(
            f"面朝 {self.pond} 池，共 {total} 条鱼，已钓 {caught} 条，剩余 {remaining} 条。"
        )

    def ready_to_cast(self, fish, water):
        # At these verified fixed stations the entire target pond is in reach.
        # Mask support verifies the fish itself, not the ray to the avatar.
        return (
            self.pond in self.route.station.ponds
            and belongs(self.pond, fish)
            and water is not None
            and water.shape == (720, 1280)
            and iv._fish_has_pond_water(fish, water)
        )

    def cast_candidates(self, hits, reach):
        water = reach
        now = lake.task_time.monotonic()
        active = [(x, y) for x, y, until in self.skip if until > now]
        allowed = iv.select_fish_shadows(list(hits), target_quality=self.quality)
        result = [
            d
            for d in allowed
            if self.ready_to_cast(d, water)
            and not any(
                (d.cx - x) ** 2 + (d.cy - y) ** 2 <= iv.SKIP_ZONE_RADIUS_PX**2
                for x, y in active
            )
        ]
        # Preserve the normal target ordering without using distance as a veto.
        return sorted(
            result,
            key=lambda d: iv._inland_cast_priority_key(
                d, prioritize_gold=self.quality == "gold_priority"
            ),
        )

    def preview_radius(self, pond, prior, age, ready, n):
        # Cross-pond positions must agree one-to-one with a live
        # observation. Always aim at the new observation.
        if (
            prior is self.transfer
            and prior[0] == pond
            and pond.endswith("2")
            and 0 <= age <= 0.95
            and n == prior[3]
            and 1 <= n <= 2
            and len(ready) == len(prior[2]) == n
            and self.same_targets(prior[2], ready)
        ):
            return 44.0
        if prior is self.transfer:
            return None
        radius = super().preview_radius(pond, prior, age, ready, n)
        if radius is not None:
            return radius
        # Only one fish remains after a catch. A slightly older preview may
        # confirm the NEW position if it is a close same-quality match.
        if (
            self.count.catches > self.visit_start
            and 0.55 <= age <= 0.80
            and prior[0] == pond
            and prior[3] == n == 1
            and len(prior[2]) == len(ready) == 1
            and self.observed_generation == self.adapter.generation
        ):
            return 44.0
        return None

    def cast_setup(self, frame):
        _, opts = super().cast_setup(frame)
        inputs = CastInputs(self.route, self.pond)
        inputs.cast_vision = getattr(self, "cv", None)
        inputs.pre_move = not getattr(self, "missing_reticle", 0)
        if (
            not inputs.pre_move
            and self.pond
            and self.pond.endswith("2")
            and hasattr(self, "cv")
        ):
            inputs.retry_vision = (self.fv, self.cv, self.missing_reticle)
        if self.supports_fast_bite:
            opts["fast_bite"] = self.fast_bite
        opts["wrap_aim_scan"] = inputs.begin_aim
        return inputs, opts

    def cast(self, target, frame, *, chained=False):
        self.handoff = None
        if self.pool_trackers:
            if not self.pond:
                raise Lost("未确认抛竿池号")
            self.adaptive = self.pool_trackers[self.pond[1]]
        plan = SixReel(self)
        if self.pool_trackers:
            # beta.3 uses this flag to get a fresh independent check only
            # when the ring is solid but the target is no longer visible.
            chained = True
        recovery = getattr(self.route, "recovery", None)
        meter = recovery.meter if isinstance(recovery, SixRecovery) else None
        before = (self.count.casts, self.count.catches) if meter is not None else None
        trace = None
        if (
            meter is not None
            and self.pond in ("A2", "B2")
            and self.route.params.get("six_debug") is True
        ):
            trace = PoolTwoTrace(self.pond, target)
        self.rt.pool_two_trace = trace
        self.rt.reel_frame = plan
        try:
            result = super().cast(target, frame, chained=chained)
        finally:
            self.rt.reel_frame = None
            self.rt.aim_pulse = None
            self.rt.aim_readout = None
            self.rt.pool_two_trace = None
            if meter is not None and before is not None:
                meter.record(
                    self.pond,
                    self.count.casts - before[0],
                    self.count.catches - before[1],
                )
        if trace is not None and before is not None:
            trace.finish(self, result, self.count.casts - before[0])
        # Preserve terminal outcomes for PondFishing.visit, even after a partial turn.
        if result.status in ("stopped", "stop", "network_failed"):
            return result
        if result.status == "cancelled" and result.cancel_reason == "no_reticle":
            self.missing_reticle = getattr(self, "missing_reticle", 0) + 1
            self.forget_target()
            self.rod_check_due = True
            self.route.event(
                f"reticle_retry pond={self.pond} misses={self.missing_reticle} pre_move=0"
            )
        else:
            self.missing_reticle = 0
        if result.status == "caught":
            self.route.wait_origin = ("caught", time.monotonic())
        if result.status == "caught" and plan.can_continue_after_result():
            reason = self.limit_reason()
            if reason:
                self.route.event(
                    f"limit pond={self.pond} reason={reason} caught={self.count.catches - self.visit_start} side={self.count.catches - self.side_start}"
                )
                if not plan.depart and (reason == "side" or not plan.next_pond):
                    # The toast may have been hidden. No early input was sent.
                    plan.apply_cap(reason)
                if reason == "side":
                    self.route.event(
                        f"side_full pond={self.pond} early={int(bool(plan.sent))} sent={plan.sent}/{plan.goal}"
                    )
            if plan.depart or plan.next_pond:
                self.handoff = plan
                if plan.depart:
                    self.route.pending_right = plan
        elif plan.sent and result.status != "caught" and not self.rt.stopped:
            raise Lost(
                f"提前转向后未确认本次鱼获，暂不补抛（{self.pond}，转向 {plan.sent}/{plan.goal}）"
            )
        if result.status == "caught" and not self.rt.stopped:
            if self.handoff:
                left = 0
            elif self.cached and self.cached[0] == self.pond:
                left = self.cached[3]
            elif plan.visible_after is not None:
                left = plan.visible_after
            else:
                left = max(0, self.remaining - 1)
            self.report_school(left)
        return result

    def leave_after_catch(self, pond):
        return (self.handoff is not None and self.handoff.pond == pond) or (
            self.visit_pond == pond and self.limit_reason() is not None
        )

    def in_pond(self, fishes, angle=0):
        return [f for f in fishes if belongs(self.pond, f)]

    @staticmethod
    def same_targets(previous, current):
        if len(current) != len(previous) or not current:
            return False
        indices = set()
        for f in current:
            matches = [
                i
                for i, old in enumerate(previous)
                if f.is_gold == old.is_gold
                and (f.cx - old.cx) ** 2 + (f.cy - old.cy) ** 2 <= 44**2
            ]
            if len(matches) != 1 or matches[0] in indices:
                return False
            indices.add(matches[0])
        return True

    def live_match(self, frame, water, prior):
        # A recent full scan already identified the school. Try one unmodified
        # v9 pass on the LIVE frame. Ambiguity, gold or drift uses standard
        # lighting correction and normal rechecks instead.
        if not (
            prior
            and prior[0] == self.pond
            and self.quality == "all"
            and len(prior[2]) == prior[3]
            and 1 <= prior[3] <= 2
            and all(not f.is_gold and f.source == "ai_fish" for f in prior[2])
            and not self.skip
            and not self.route.early_dx
            and water is not None
        ):
            return None
        age = time.monotonic() - prior[1]
        radius = self.preview_radius(self.pond, prior, age, prior[2], prior[3])
        if not radius:
            return None
        detector = lake.get_fish_detector()
        if not detector:
            return None
        mask = iv.build_inland_exclusion_mask(
            frame, mask_route_line=False, water_mask=water
        )
        detections = detector.detect(
            frame,
            conf_fish=0.45,
            conf_gold=iv.INLAND_AI_CONF_GOLD,
            min_y=65,
            max_y=450,
            hud_mask=mask,
            water_mask=water,
            max_water_dist_px=iv.INLAND_WATER_MAX_DIST_PX,
            player_xy=iv.PLAYER_SCREEN_CENTER,
        )
        hits = self.in_pond(detections)
        if any(d.is_gold for d in hits) or not self.same_targets(prior[2], hits):
            return None
        self.route.event(
            f"live_match pond={self.pond} age_ms={round(age * 1000)} transfer={int(prior is self.transfer)}"
        )
        return [
            iv.FishShadow(
                cx=d.cx,
                cy=d.cy,
                box=d.box,
                area_px=d.area_px,
                dist_to_player=d.dist_to_player,
                is_gold=d.is_gold,
                peak_contrast=round(d.confidence * 100, 1),
                source="ai_fish",
            )
            for d in hits
        ]

    def detect(self, frame, water=None, *, escape=False, weak=False):
        if not escape and self.live_preview and self.live_preview[0] is frame:
            _, prior = self.live_preview
            self.live_preview = None
            fresh = self.live_match(frame, water, prior)
            if fresh:
                return fresh
        # Bypass the old layout's narrow, centred mask. The hook has its own
        # matching logic while the camera moves through the cast animation.
        hits = PondFishing.detect(self, frame, water, escape=escape, weak=weak)
        return hits if escape else self.in_pond(hits)

    def view_ok(self, frame):
        # Avoid duplicate line detection for the same immutable capture.
        cached = getattr(self, "_pose", None)
        if (
            cached
            and cached[0] is frame
            and cached[1] == self.route.station
            and cached[2] == self.adapter.generation
        ):
            return cached[3]
        ok = bank_pose(self.route.station, frame, pair_grid(frame)) is not None
        self._pose = (frame, self.route.station, self.adapter.generation, ok)
        return ok

    def observe_school(self, frame, *, check_margin=False, water=None):
        observed_at = lake.task_time.monotonic()
        if water is None:
            seg = self.segment(frame)
            water = seg.water_mask if seg is not None else None
        station = self.route.station
        coverage = water_fractions(water, station)
        if not self.view_ok(frame) or not pond_water_ok(
            frame, station, self.pond, coverage
        ):
            self.motion_key = None
            self.observed_frame = self.observed_water = self.cached = None
            self.route.last = frame
            raise UnclearWater(
                f"{station.name} 暂未确认 {self.pond} 水面，左右覆盖率 {coverage[0]:.1%}、{coverage[1]:.1%}"
            )
        ready, n = super().observe_school(frame, check_margin=check_margin, water=water)
        if self.pool_trackers:
            key = (self.route.leg, self.adapter.generation, self.pond, n)
            if not self.pond:
                raise Lost("未确认观测池号")
            history = self.pool_trackers[self.pond[1]].pond_patrol
            if history is None:
                raise Lost("未初始化鱼影追踪")
            if key != self.motion_key:
                history.observe(frame, [], observed_at)
                self.motion_key = key
            # Never infer velocity from ambiguous partial counts or a dry hint.
            live = [d for d in ready if d.source == "ai_fish"]
            history.observe(
                frame, live if len(live) == n and n <= 2 else [], observed_at
            )
        room = self.room()
        self.seen = min(n, room)
        return ready[:room], self.seen

    def cache_scan(self, pond, frame, stage):
        # A speculative scan in the landing animation must not abort a catch.
        try:
            super().cache_scan(pond, frame, stage)
        except UnclearWater as exc:
            self.route.event(f"skip_preview {exc}")

    def retry_scan(self, frame, read):
        # Repeat the entire read, including both frames of a fish confirmation.
        # A bad observation is neither proof of an empty pond nor a cast failure.
        for attempt in range(6):
            try:
                return read(frame)
            except UnclearWater as exc:
                self.route.event(f"water_retry attempt={attempt + 1} {exc}")
                if attempt == 5:
                    raise
                self.route.check_motion()
                self.rt.sleep(0.12)
                self.route.check_motion()
                frame = self.check_hud()

    def preview_water(self, pond, frame, prior, now):
        if prior and prior[3] == 0:
            return None
        return super().preview_water(pond, frame, prior, now)

    def confirm(self, pond, frame):
        self.verified_empty = None
        began = perf_counter()
        confirm = super().confirm
        if self.cached and (
            self.observed_generation != self.adapter.generation
            or self.observed_frame is frame
        ):
            self.cached = None
        empty_pair = self.empty_preview(pond)
        prev = self.observed_frame
        if self.cached and self.route.params.get("fast_aim", True):
            self.live_preview = (frame, self.cached)
        try:
            found = self.retry_scan(frame, lambda current: confirm(pond, current))
        finally:
            self.live_preview = None
            self.transfer = None
        if (
            empty_pair
            and not found
            and not self.seen
            and not self.remaining
            and self.observed_frame is frame
            and prev is not None
            and self.observed_generation == self.adapter.generation
            and self.adapter.foreground()
            and not np.array_equal(
                prev[95:455:5, 120:1160:5], frame[95:455:5, 120:1160:5]
            )
            and pond_water_ok(
                frame,
                self.route.station,
                pond,
                water_fractions(self.observed_water, self.route.station),
                reel=True,
            )
        ):
            self.verified_empty = pond
        if found or self.seen:
            # Do not keep a historical high count after a newer match.
            # Only a final valid empty check may report a cleared pond.
            self.remaining = max(int(bool(found)), self.seen)
            self.report_school(self.remaining)
        if found:
            self.route.aim_latency = (
                getattr(self, "hud_ms", 0),
                round((perf_counter() - began) * 1000),
                perf_counter(),
            )
        return found

    def empty_preview(self, pond):
        prior = self.cached
        return bool(
            prior
            and prior[0] == pond
            and pond.endswith(("2", "3"))
            and not self.skip
            and not self.remaining
            and not prior[2]
            and prior[3] == 0
            and self.observed_generation == self.adapter.generation
            and self.observed_frame is not None
            and self.observed_water is not None
            and 0 <= time.monotonic() - prior[1] < 0.85
            and pond_water_ok(
                self.observed_frame,
                self.route.station,
                pond,
                water_fractions(self.observed_water, self.route.station),
                reel=True,
            )
        )

    def seed_landing(self, pond):
        sample, self.route.seed = getattr(self.route, "seed", None), None
        if (
            sample is None
            or pond != self.route.station.ponds[0]
            or not sample.usable(self.route)
            or not fv.is_idle_hud(self.fv, sample.frame)
        ):
            return
        # Reuse arrival pixels, and the water mask if verification needed it.
        # Observation two still passes the full HUD, focus and live fish checks.
        try:
            ready, n = self.observe_school(sample.frame, water=sample.water)
        except UnclearWater:
            return
        self.cached = (pond, sample.time, ready, n)
        self.route.event(f"landing_preview pond={pond} count={n} ready={len(ready)}")

    def visit(self, pond):
        prior, self.handoff = self.handoff, None
        self.begin_visit(pond)
        self.verified_empty = None
        self.transfer = None
        self.last_progress = None
        self.seen = 0
        self.missing_reticle = 0
        if not (
            prior
            and prior.next_pond == pond
            and prior.leg == self.route.leg
            and prior.generation == self.adapter.generation
            and self.cached
            and self.cached[0] == pond
            and prior.pond == pond[0] + "3"
            and self.adapter.foreground()
        ):
            self.cached = self.observed_water = self.observed_frame = None
        else:
            self.transfer = self.cached
        self.remaining = 0
        self.skip.clear()
        if self.limit_reason() is not None:
            self.cached = self.transfer = self.route.seed = None
            self.report_school(0)
            self.route.event(f"skip_full_{self.limit_reason()} pond={pond}")
            return False
        self.seed_landing(pond)
        return self.work_pond(pond)

    def forget_target(self):
        """Keep counts, but never aim from a pre-recovery frame or stale velocity."""
        self.cached = self.transfer = self.live_preview = None
        self.verified_empty = self.observed_frame = self.observed_water = None
        self.observed_generation = self.motion_key = None
        self.confirmed_at = 0.0
        self.route.seed = None

    def defer_pond(self, pond, reason):
        # An inconclusive scan is not an empty pond. Never turn on an unverified
        # pose, or allow a deferred cast to count towards either catch limit.
        r = self.route
        r.check_motion()
        if r.pending_right is not None or self.adapter.buttons:
            raise Lost("余鱼复核时仍在操作，无法安全换池")
        self.forget_target()
        self.skip.clear()
        for attempt in range(2):
            frame = self.check_hud()
            if pond_limit_reached(self):
                return True
            r.check_motion()
            if (
                fv.is_idle_hud(self.fv, frame)
                and self.view_ok(frame)
                and r.verify(r.station, frame)
            ):
                break
            if not attempt:
                r.stand(pond)
        else:
            raise Lost("余鱼复核后无法安全确认钓位或空闲界面")
        if pond_limit_reached(self):
            return True
        r.check_motion()
        self.handoff = None
        r.event(
            f"defer pond={pond} reason={reason} caught={self.count.catches - self.visit_start} visible={self.seen}"
        )
        self.rt.log(f"{pond} 池{reason}，本圈先跳过余鱼，下圈再检查。")
        return False

    def work_pond(self, pond):
        # Give a target which first becomes castable on the final recheck
        # one real confirmation pass. Never count a failed cast as a catch.
        attempt = dropouts = 0
        # Bound even a malformed engine outcome. Per pond at most two
        # successful catches can advance the retry budget.
        reason = "多次复核未确认钓完"
        for _ in range(10):
            before = self.count.catches
            checkpoint = self.stamina.precheck_counts()
            try:
                if super().visit(pond):
                    return True
                if self.leave_after_catch(pond):
                    self.route.event(f"reel_clear pond={pond}")
                    return False
                if self.verified_empty == pond:
                    self.report_school(0)
                    self.route.event(f"clear pond={pond} proof=two_fresh_frames")
                    return False
                # An expired skip zone / transient detection is not proof of an
                # empty pond. Take a fresh look without masking any failed cast.
                self.skip.clear()
                self.rt.sleep(0.18)
                frame = self.check_hud()
                if pond_limit_reached(self):
                    return True
                if not self.view_ok(frame):
                    self.route.stand(pond)
                    frame = self.check_hud()
                    if pond_limit_reached(self):
                        return True
                    if not self.view_ok(frame):
                        raise UnclearWater("复核余鱼时镜头偏离")
                ready, count = self.retry_scan(
                    frame,
                    lambda current: self.observe_school(current, check_margin=True),
                )
                self.report_school(count)
                if not count:
                    self.route.event(f"clear pond={pond}")
                    return False
                if self.count.catches > before:
                    # Even a catch on the very last attempt earns fresh confirmation
                    # time for the other fish. Never reset for a cast or a hint.
                    self.route.event(
                        f"retry_progress pond={pond} caught={self.count.catches - before}"
                    )
                    attempt = 0
                else:
                    attempt += 1
                if self.missing_reticle >= 3:
                    reason = "多次未识别到浮漂"
                    break
                if attempt >= (4 if ready else 3):
                    reason = "仍有鱼影但未能锁定"
                    break
                if ready:
                    # Use this observation as the first half of the next match.
                    self.cached = (pond, time.monotonic(), ready, count)
                self.route.event(
                    f"recheck pond={pond} visible={count} castable={len(ready)} attempt={attempt}"
                )
            except PondAborted:
                if self.rt.stopped:
                    raise TaskStopped("手动停止")
                if not self.retry_hidden_food_hud(checkpoint):
                    raise
                if stop_reason := self.stop.timed_stop():
                    self.count.stop_reason = str(stop_reason)
                    return True
            except UnclearWater as exc:
                dropouts += 1
                self.route.event(
                    f"pond_recover pond={pond} pass={dropouts} error={exc}"
                )
                self.route.check_motion()
                if dropouts >= 2:
                    reason = "水面识别不稳定"
                    break
                self.forget_target()
                self.skip.clear()
                self.rt.sleep(0.25)
                if pond_limit_reached(self):
                    return True
                self.route.check_motion()
                self.route.stand(pond)
        return self.defer_pond(pond, reason)


class EfficiencyMeter:
    """One clock for the entire task, including retries and interrupted crossings."""

    PERIOD = 1800.0

    def __init__(self, fishing):
        self.s = fishing
        self.started = time.monotonic()
        self.due = self.started + self.PERIOD
        self.recent = deque()
        self.pools = {n: [0, 0] for n in "123"}
        self.recasts = self.meals = self.meal_resumes = 0
        self.recoveries = 0
        self.recovering = None
        self.recovery_s = 0.0

    def record(self, pond, casts, hits):
        if not pond or casts < 0 or hits < 0:
            return
        row = self.pools[pond[1]]
        row[0] += casts
        row[1] += hits
        self.recasts += max(0, casts - 1)
        if hits:
            self.recent.append((time.monotonic(), hits))

    def pause(self):
        if self.recovering is None:
            self.recovering = time.monotonic()
            self.recoveries += 1

    def resume(self):
        if self.recovering is not None:
            self.recovery_s += time.monotonic() - self.recovering
            self.recovering = None

    def report(self, *, final=False):
        now = time.monotonic()
        if not final and now < self.due:
            return
        elapsed = now - self.started
        if elapsed <= 0:
            return
        self.due = self.started + (int(elapsed / self.PERIOD) + 1) * self.PERIOD
        while self.recent and self.recent[0][0] <= now - self.PERIOD:
            self.recent.popleft()
        recent = sum(n for _, n in self.recent)
        count = self.s.count
        rate = count.catches * 3600 / elapsed
        seconds = self.recovery_s + (
            now - self.recovering if self.recovering is not None else 0
        )
        ratios = []
        for number, (casts, hits) in self.pools.items():
            value = f"{100 * hits / casts:.1f}%" if casts else "—"
            ratios.append(f"{number}池 {value}")
        pairs = " ".join(f"pool{n}={h}/{c}" for n, (c, h) in self.pools.items())
        self.s.route.event(
            f"efficiency final={int(final)} elapsed={elapsed:.1f} casts={count.casts} "
            f"caught={count.catches} per_hour={rate:.2f} recent={recent} {pairs} "
            f"recasts={self.recasts} recoveries={self.recoveries} recovery_s={seconds:.2f} "
            f"meal_keys={self.meals} meal_resumes={self.meal_resumes}"
        )
        if not self.s.rt.stopped:
            h, rem = divmod(int(elapsed), 3600)
            self.s.rt.log(
                f"【六池效率】{h:02d}:{rem // 60:02d}:{rem % 60:02d}  钓获 {count.catches} 条，"
                f"{rate:.1f} 条/小时，近30分钟 {recent} 条。{'，'.join(ratios)}。"
                f"重抛 {self.recasts} 次，恢复 {self.recoveries} 次共 {seconds:.1f} 秒，"
                f"途中进食后直接续行 {self.meal_resumes}/{self.meals} 次。"
            )


class _RecoveryLimitReached(Exception):
    """Unwind nested search and key holds without counting a failed recovery."""


class SixRecovery:
    """Keep one fishing session and its counters across interrupted visits and crossings."""

    CROSSING_YAW_LIMIT = 1.3
    DEFAULT_STALLED_RETRIES = 10
    MAX_STALLED_RETRIES = 30
    WALK_SECONDS = 8.0
    STALL_SECONDS = 3.0

    def __init__(self, fishing):
        self.s = fishing
        self.r = fishing.route
        self.rt = self.r.rt
        self.a = self.r.adapter
        self.generation = self.a.generation
        self.day = server_day_key()
        self.seeking = False
        self.next_poll = 0.0
        self.blocked = 0
        self.failures = 0
        limit = str(self.r.params.get("recovery_attempts", ""))
        self.retry_limit = (
            int(limit)
            if limit.isascii() and limit.isdecimal() and len(limit) <= 2
            and 1 <= int(limit) <= self.MAX_STALLED_RETRIES
            else self.DEFAULT_STALLED_RETRIES
        )
        self.search_turn = 0
        self.search_aligned = False
        self.progress = None
        self.first_failure = ""
        self.meter = EfficiencyMeter(fishing)

    def check_limit(self) -> None:
        if pond_limit_reached(self.s):
            raise _RecoveryLimitReached

    def guard(self):
        self.check_limit()
        if not self.a.window_alive():
            raise GameWindowClosed("游戏窗口已关闭")
        if self.a.generation != self.generation or not self.a.foreground():
            raise FocusLost()

    def limit_reached(self) -> bool:
        self.guard()
        reason = self.s.stop.check(self.s.count.catches) or self.s.stop.timed_stop()
        if not reason:
            return False
        self.s.count.stop_reason = reason
        return True

    def watch(self, frame):
        """Route captures only. The native cast/reel loop owns its own popup checks."""
        if self.seeking:
            self.guard()
            if (reason := self._view_blocker(frame)) is not None:
                raise Lost(f"搜点时暂停转向，{reason}")
            return
        if self.a.buttons:
            return
        now = time.monotonic()
        if now < self.next_poll:
            return
        self.next_poll = now + 0.45
        self.check_day()
        # Let one animation frame pass. Do not OCR or click while walking.
        if (
            lake.has_fishing_blocking_popup_cue(frame)
            or not fv.is_idle_hud(self.s.fv, frame)
            or lake._is_blurred_rod_occluded(self.s.fv, frame)
        ):
            self.blocked += 1
            if self.blocked >= 2:
                raise Lost("巡回途中钓鱼界面被遮挡")
        else:
            self.blocked = 0

    def check_day(self):
        today = server_day_key()
        if today != self.day:
            self.day = today
            self.r.event("daily_rollover")
            raise Lost("已过每日 06:00 刷新时间，复查钓鱼界面")

    def crossing_food(self, frame: Frame, *, allow_eat: bool) -> float | None:
        """The service owns all food input. Resume only on a fresh, aligned HUD."""
        self.guard()
        if self.a.buttons or self.s.stop.timed_stop() or not self.clear_view(frame):
            self.s.food_watch.discard_portable_sample()
            return None
        self.r.check_motion()
        start = time.monotonic()
        released_at = None

        def release():
            nonlocal released_at
            if released_at is None:
                released_at = time.monotonic()
                self.a.release()

        def aligned(img: Frame) -> bool:
            self.guard()
            if released_at is not None or self.a.buttons or self.s.stop.timed_stop():
                return False
            yaw = pair_grid(img)
            return bool(yaw is not None and abs(yaw) <= self.CROSSING_YAW_LIMIT)

        result = self.s.food_watch.try_portable_food(
            frame,
            policy=ToolIdlePolicy(
                is_idle=self.clear_view,
                release_controls=release,
                continue_moving=aligned,
                dialogue=lambda img: self.s.dialog.detect(img) is not None,
                label="双排六池",
                strategy="six_ponds",
            ),
            allow_eat=allow_eat,
        )
        if result is None:
            return None
        if isinstance(result, StaminaStopped):
            raise TaskStopped("手动停止")
        if not isinstance(result, StaminaReady):
            raise PondAborted(result.stop_reason)
        self.s.count.eats += result.eats_added
        self.meter.meals += result.eats_added
        self.check_day()
        # The shared engine can finish on the first idle frame. Wait briefly
        # for two independent, aligned frames rather than abandoning the leg.
        previous = None
        for _ in range(8):
            self.guard()
            fresh = self.rt.capture()
            self.guard()
            if released_at is None and (not aligned(fresh) or blocking_popup_cue(fresh) is not None):
                release()
            # The frame that triggered release cannot confirm a safe heading.
            fresh_view = fresh is not result.frame and fresh is not frame and self.clear_view(fresh)
            yaw = pair_grid(fresh) if fresh_view else None
            if yaw is not None and abs(yaw) <= self.CROSSING_YAW_LIMIT:
                if previous is not None and fresh is not previous:
                    break
                previous = fresh
            else:
                previous = None
            self.rt.sleep(0.12)
        else:
            raise Lost("进食后无法确认原方向")
        if self.s.dialog.detect(fresh) is not None:
            raise Lost("进食后界面出现对话，暂停移动")
        self.guard()
        self.blocked = 0
        self.next_poll = 0.0
        self.r.keep_running()
        self.meter.meal_resumes += result.eats_added
        elapsed = time.monotonic() - start
        event = "meal_resume" if result.eats_added else "meal_skipped"
        moving = max(0.0, released_at - start) if released_at is not None else elapsed
        self.r.event(
            f"{event} seconds={elapsed:.3f} moving={moving:.3f} "
            f"paused={int(released_at is not None)} eaten={result.eats_added}"
        )
        return max(0.0, elapsed - moving)

    def clear_popup(self):
        """The inland action checks the live HUD, OCR, card/guide order and cooldowns."""
        self.guard()
        cleared = lake._clear_startup_blocking_popup(
            self.rt, self.s.fv, allow_blurred_rod_hint=True
        )
        self.guard()
        if cleared:
            self.r.event("fishing_popup_cleared")
            self.rt.log("已处理钓鱼弹窗，重新确认钓位。")

    def reset(self):
        r, s = self.r, self.s
        self.blocked = 0
        self.rt.reel_frame = self.rt.aim_pulse = self.rt.aim_readout = None
        self.a.release()
        r.hold_generation = None
        r.pending_right = r.quick = r.seed = r.verified = r.wait_origin = None
        r.trusted_leg = None
        r.aim_latency = None
        s.forget_target()
        s.handoff = s._pose = s.fv.hooked_at = s.fv.first_check = None
        s.skip.clear()
        s.rod_check_due = False
        s.popup = lake._PatrolPopupState()
        s.count.range_retry = None
        if s.food_watch is not None:
            s.food_watch.discard_portable_sample()

    def _view_blocker(self, frame: Frame) -> str | None:
        if self.a.buttons:
            return "鼠标按键尚未释放"
        if not fv.is_idle_hud(self.s.fv, frame):
            return "未识别到空闲主界面"
        if not self.s.fv.is_fishing_rod_equipped(frame):
            return "未确认已装备鱼竿"
        if (cue := blocking_popup_cue(frame)) is not None:
            return f"疑似弹窗（{cue}）"
        return None

    def clear_view(self, frame: Frame) -> bool:
        return self._view_blocker(frame) is None

    def idle_frame(self, delay=0.0):
        """Never steer or walk on an active cast, menu or uncertain foreground."""
        self.guard()
        if delay:
            self.rt.sleep(delay)
            self.guard()
        frame = self.rt.capture()
        self.guard()
        if (reason := self._view_blocker(frame)) is not None:
            raise Lost(f"等待钓鱼主界面和空闲鱼竿，{reason}")
        return frame

    def locate(self, frame, *, yaw=None, stationary=False):
        """At rest, accept a centered corner and corroborated water without the bank-edge cue."""
        r = self.r
        if yaw is None:
            yaw = pair_grid(frame)
        if yaw is None or abs(yaw) > 2.0:
            return None
        corner = white_corner(frame)
        for step in (0, 1):
            station = ROUTE[(r.start_index + r.leg + step) % len(ROUTE)]
            if not centered(station, corner) or abs(corner.yaw - yaw) >= 1.8:
                continue
            mark = bank_pose(station, frame, yaw, corner)
            if mark is None:
                continue
            edges = bank_edges(frame, station, mark)
            if not edges and not stationary:
                continue
            seg = r.seg.segment(frame, refine_white_line_cv=False)
            if seg is None:
                continue
            water = water_fractions(seg.water_mask, station)
            if not valid_water(station, water):
                continue
            if not edges:
                # Only relax the edge cue with a complete waterfall and a strong
                # water mask. A few bright snow pixels are insufficient.
                if landmark(station, frame) is None:
                    continue
                if station.double:
                    if min(water) < 0.60:
                        continue
                elif water[0] < 0.60 or water[1] > 0.15:
                    continue
            return step, corner, mark
        return None

    @staticmethod
    def consistent(first, second):
        if first is None or second is None or first[0] != second[0]:
            return False
        return (
            abs(first[1].x - second[1].x) <= 14
            and abs(first[1].y - second[1].y) <= 12
            and abs(first[2] - second[2]) <= 14
        )

    def confirm(self, frame):
        first = self.locate(frame, stationary=True)
        if first is None:
            return False
        fresh = self.idle_frame(0.14)
        if frame is fresh:
            return False
        second = self.locate(fresh, stationary=True)
        if not self.consistent(first, second):
            return False
        return self.accept(fresh, second)

    def accept(self, fresh, second):
        self.guard()
        advance = second[0]
        if self.r.leg == 0 and self.s.visit_leg is None:
            # No completed leg at an unconfirmed startup.
            self.r.start_index = (self.r.start_index + advance) % len(ROUTE)
            advance = 0
        self.r.leg += advance
        self.r.trusted_leg = self.r.leg
        self.r.last = fresh
        self.r.recovered = True
        self.search_turn = 0
        self.search_aligned = False
        # If we ended up back at the departure bank, the previous turn may
        # have slid along the wall. Make the next turn with movement released.
        self.r.stationary_departure = advance == 0
        self.meter.resume()
        self.r.event(
            f"recovery_confirm station={self.r.station.name} advanced={advance} mark={second[2]}"
        )
        self.rt.log(
            f"已连续两帧确认 {self.r.station.name}，继续钓鱼，累计钓获 {self.s.count.catches} 条。"
        )
        return True

    def walk_to_corner(self):
        """Release forward as soon as two fresh frames confirm the same bank."""
        self.guard()
        started = time.monotonic()
        previous = prior_frame = prior_match = found = None
        steady = 0
        self.r.event(f"recovery_forward turn={self.search_turn}")
        with self.rt.pressed_keys(["forward"]):
            for _ in range(54):
                remaining = self.WALK_SECONDS - (time.monotonic() - started)
                if remaining <= 0:
                    break
                frame = self.idle_frame(min(0.15, remaining))
                if self.seeking and self.limit_reached():
                    return False
                yaw = pair_grid(frame)
                if yaw is None or abs(yaw) > 5:
                    break
                match = self.locate(frame, yaw=yaw)
                if frame is not prior_frame and self.consistent(prior_match, match):
                    found = (frame, match)
                    break
                prior_frame, prior_match = frame, match
                # A plain stretch of pavement can look static while crossing.
                # Include the road edges and give the character time to traverse it.
                sample = frame[490:692:4, 240:1050:4]
                if previous is not None and previous.shape == sample.shape and sample.size:
                    changed = float(np.mean(cv2.absdiff(previous, sample) > 14))
                    steady = steady + 1 if changed < 0.025 else 0
                previous = sample.copy()
                if match is None and time.monotonic() - started >= self.STALL_SECONDS and steady >= 6:
                    break
        self.guard()
        self.r.event(
            f"recovery_walk_end seconds={time.monotonic() - started:.3f} confirmed={int(found is not None)}"
        )
        return found is not None and self.accept(*found)

    def water_on_right(self, frame: Frame, *, yaw: float | None = None) -> bool:
        """An aligned side view can face along the wrong side of the road.

        Use this cue only to choose a camera scan.
        """
        heading = pair_grid(frame) if yaw is None else yaw
        if heading is None or abs(heading) > 2.0:
            return False
        seg = self.r.seg.segment(frame, refine_white_line_cv=False)
        if seg is None:
            return False
        mask = seg.water_mask
        left, right = water_fractions(mask, ROUTE[0])
        return bool(
            left < 0.10 and right > 0.65
            and np.mean(mask[490:620, 740:1050] > 0) > 0.60
            and np.mean(mask[490:620, 240:530] > 0) < 0.10
        )

    def departure_obstacle(self, frame: Frame, yaw: float) -> str | None:
        """Probe only when normal travel has failed to produce an arrival."""
        match = self.locate(frame, yaw=yaw)
        if match is not None and match[0] == 0:
            return "仍在出发钓位"
        if self.water_on_right(frame, yaw=yaw):
            return "水面仅在右侧"
        return None

    def seek(self):
        """Recheck the current bank, then search along a confirmed grid axis."""
        r = self.r
        frame = self.idle_frame()
        if self.confirm(frame):
            return True
        # Recheck locally before resetting pitch or issuing any movement.
        frame = self.idle_frame(0.15)
        if self.confirm(frame):
            return True
        if pair_grid(frame) is None or self.failures > 1:
            self.guard()
            r.top(initial=True)
            frame = self.idle_frame(0.12)
            if self.confirm(frame):
                return True
        yaw = pair_grid(frame)
        self.guard()
        if yaw is None:
            # A small look around can make a grid line visible. Do not walk yet.
            r.burst(round(15 * r.ppd))
            return False
        # If the HUD was lost between turning and walking, only trim the
        # current heading on retry. Repeating the quarter-turn would reverse us.
        r.turn(0 if self.search_aligned else self.search_turn)
        self.search_aligned = True
        frame = self.idle_frame(0.12)
        if self.confirm(frame):
            return True
        yaw = pair_grid(frame)
        if yaw is None or abs(yaw) > 2:
            return False
        # A road grid is ambiguous modulo 90 degrees. With water only on the
        # right, look toward the water before walking. Require independent views.
        if not self.search_turn and self.water_on_right(frame, yaw=yaw):
            second = self.idle_frame(0.12)
            if second is frame or not self.water_on_right(second):
                return False
            self.r.event("recovery_right_water")
            self.rt.log("连续两帧仅右侧有水，原地转向复查钓位。")
            for _ in range(2):
                self.guard()
                r.turn(90)
                frame = self.idle_frame(0.14)
                if self.confirm(frame):
                    return True
            if self.water_on_right(frame):
                return False
        elif not self.search_turn and self.failures == 2:
            # A failed forward search may have ended one quarter turn away
            # from the bank. Look around once before leaving the corner.
            if self.scan_headings():
                return True
            frame = self.idle_frame()
        yaw = pair_grid(frame)
        if yaw is None or abs(yaw) > 2:
            return False
        direction = {0: "沿道路直行", 90: "右转 90° 后直行", -90: "左转 90° 后直行"}
        self.rt.log(f"钓位仍不明确，本段{direction[self.search_turn]}，沿途复查钓位。")
        if self.walk_to_corner():
            return True
        if self.seeking and self.limit_reached():
            return False
        # Keep the two travel axes fixed across retries. Only look all the way
        # around after a pair of legs, and restore the travel bearing on a miss.
        self.search_turn = -90 if self.search_turn == 90 else 90
        self.search_aligned = False
        return self.search_turn == -90 and self.scan_headings()

    def scan_headings(self) -> bool:
        for i in range(4):
            frame = self.idle_frame(0.16)
            if self.confirm(frame):
                return True
            self.guard()
            if self.seeking and self.limit_reached():
                return False
            self.r.event(f"recovery_turn step={i + 1}")
            self.r.turn(90)
        return False

    def restore(self):
        # Use the stock reconnect, stale line, stamina and stacked-dialog checks.
        # Keep movement released until a bank has been verified.
        self.guard()
        self.clear_popup()
        self.guard()
        self.s.check_hud()
        self.guard()
        self.s.equip()
        self.guard()
        self.seeking = True
        self.r.hold_generation = self.generation
        try:
            if not self.seek() and not self.limit_reached():
                raise Lost("本次未确认钓位，松键等待后换方向重试")
        finally:
            self.seeking = False
            self.r.hold_generation = None

    def run(self):
        started = False
        r, s = self.r, self.s
        r.recovery = self
        try:
            while not self.rt.stopped:
                self.guard()
                try:
                    if not started:
                        self.clear_popup()
                        s.start_session()
                        started = True
                    else:
                        self.restore()
                    self.guard()
                    s.count.stop_reason = s.count.telemetry_stop_reason = ""
                    self.meter.resume()
                    completed = r.run(s)
                    if completed or self.rt.stopped:
                        return completed
                    raise Lost("巡回提前返回，重新确认游戏画面")
                except Lost as exc:
                    self.meter.pause()
                    self.reset()
                    self.guard()
                    self.meter.report()
                    progress = (r.leg, s.count.catches)
                    self.failures = (
                        self.failures + 1 if self.progress == progress else 1
                    )
                    self.progress = progress
                    if self.failures == 1:
                        self.first_failure = str(exc)
                        self.search_turn = 0
                        self.search_aligned = False
                    if self.failures > self.retry_limit:
                        raise PondAborted(
                            f"连续 {self.retry_limit} 次恢复仍无进展，已停止。"
                            f"首次原因：{self.first_failure}；最后原因：{exc}"
                        ) from exc
                    delay = min(8.0, 0.6 * self.failures)
                    r.event(
                        f"recovery attempt={self.failures} limit={self.retry_limit} delay={delay:.1f} error={type(exc).__name__} {exc}"
                    )
                    if self.failures in (1, self.retry_limit) or self.failures % 5 == 0:
                        self.rt.log(
                            f"六池自动恢复第 {self.failures}/{self.retry_limit} 次，{exc}。已松开按键，等待复查。"
                        )
                    while delay > 0:
                        self.guard()
                        if self.limit_reached():
                            return True
                        self.rt.sleep(min(0.5, delay))
                        delay -= 0.5
            return False
        except _RecoveryLimitReached:
            return True
        finally:
            r.recovery = None
            self.a.release()
            if (
                started
                and not self.rt.stopped
                and self.a.generation == self.generation
                and self.a.foreground()
            ):
                self.meter.report(final=True)


class ReachedSingleBank(Exception):
    """A verified short leg completed while recovering from a lost fishing pose."""


class SixPatrol(Patrol):
    grid_period = 90
    measure = staticmethod(pair_grid)

    def __init__(self, rt, folder, params):
        super().__init__(rt, folder, params)
        self.ppd = BASE_PPD
        self.scale_samples = 2
        self.seg = None
        self.start_index = 0
        self.pending_right = None
        self.hold_generation = None
        self.trusted_leg = None
        self.fishing_vision = None
        self.movement = set()
        self.movement_keys = ExitStack()
        self.verified = self.seed = self.quick = None
        self.wait_origin = None
        self.saver = None
        self.trace_counts = {}
        self.calibration_guard = None

        rt.six_debug = SixDebug(rt) if params.get("six_debug") is True else None
        self.recovery = None
        self.recovered = False
        self.stationary_departure = False

    def save_pool_two(self, trace):
        """Bound full-frame, UID-masked evidence to eight incidents per side per run."""
        number = self.trace_counts.get(trace.pond, 0) + 1
        if not self.params.get("six_debug") or number > 8 or self.saver is None:
            return
        self.trace_counts[trace.pond] = number
        stem = f"pool2_{trace.pond}_{number:02d}"

        def write(name, frame):
            try:
                masked, _ = diagnostic_image(frame, full_frame=True)
                ok, data = cv2.imencode(".png", masked)
                if ok:
                    (self.folder / f"{stem}_{name}.png").write_bytes(data.tobytes())
            except (OSError, ValueError, cv2.error) as exc:
                Patrol.event(self, f"pool2_image_error {stem} {type(exc).__name__}")

        self.event(f"pool2_images stem={stem}")
        for name, frame in (
            ("pre", trace.before),
            ("first", trace.first),
            ("last", trace.last),
        ):
            if frame is not None:
                self.saver.submit(write, name, frame.copy())

    def event(self, text, snapshot=None):
        if self.rt.six_debug is not None:
            self.rt.six_debug.event(text)
        if not self.params.get("six_debug") and snapshot != "failed":
            snapshot = None
        if self.calibration_guard is not None:
            # Calibration saves its own masked evidence, not raw travel frames.
            return super().event(text)
        # Keep text synchronous. Compress diagnostic PNGs outside the input path.
        if snapshot is None or self.saver is None or self.last is None:
            return super().event(text, snapshot)
        super().event(text)

        def write(image):
            try:
                masked, _ = diagnostic_image(image, full_frame=True)
                ok, encoded = cv2.imencode(".png", masked)
                if not ok:
                    raise OSError("诊断图编码失败")
                data = encoded.tobytes()
                (self.folder / (snapshot + ".png")).write_bytes(data)
                if snapshot.startswith("arrival_") and fast:
                    (self.folder / snapshot.replace("arrival_", "ready_")).with_suffix(
                        ".png"
                    ).write_bytes(data)
            except (OSError, cv2.error) as error:
                Patrol.event(self, f"snapshot_error {snapshot}: {type(error).__name__}")

        fast = self.quick is not None
        self.saver.submit(write, self.last.copy())

    @property
    def station(self):
        return ROUTE[(self.start_index + self.leg) % len(ROUTE)]

    def capture(self):
        frame = super().capture()
        if self.calibration_guard is not None:
            self.calibration_guard(frame)
        if self.recovery is not None and self.recovery.seeking:
            self.recovery.watch(frame)
        return frame

    def check_motion(self):
        if self.rt.stopped:
            raise TaskStopped("手动停止")
        # The cast loop owns settlement until it clears its reel callback.
        # During travel, even a HUD wait can consume the remaining time.
        if self.recovery is not None and self.rt.reel_frame is None:
            self.recovery.check_limit()
        if (
            not self.adapter.foreground()
            or self.adapter.generation != self.hold_generation
        ):
            raise Lost("六池移动中失焦")

    def resume_single(self, frame):
        # A fresh a1 run never inherits progress. Single banks are symmetric:
        # use the last failed run only for the label, then verify the actual view.
        if landmark(ROUTE[0], frame) is not None:
            return
        shifted = (
            self.recovery_offset(frame) if landmark(ROUTE[1], frame) is None else None
        )
        if shifted is None and landmark(ROUTE[1], frame) is None:
            return
        previous = max(
            (
                d
                for d in self.folder.parent.glob("????????_??????_??????")
                if d.name < self.folder.name and d.is_dir()
            ),
            default=None,
        )
        if previous is None or not (previous / "failed.png").is_file():
            return
        try:
            lines = (previous / "route.log").read_text(encoding="utf8").splitlines()
        except OSError:
            return
        for line in reversed(lines):
            parts = line.split(maxsplit=3)
            if len(parts) != 4 or parts[2] not in ("next", "ready"):
                continue
            name = parts[3].split()[0]
            if parts[2] != "ready":
                return
            if name in ("a2", "b2") and shifted is None:
                idx = 1 if name == "a2" else 3
                if not self.verify(ROUTE[idx], frame):
                    return
            elif name in ("a1", "b1") and shifted is not None:
                # Only keep the old label if the same lateral error is visible.
                try:
                    prev = cv2.imdecode(
                        np.fromfile(previous / "failed.png", np.uint8), 1
                    )
                    old = (
                        white_corner(prev)
                        if prev is not None and prev.shape[:2] == (720, 1280)
                        else None
                    )
                except (OSError, cv2.error):
                    return
                if (
                    old is None
                    or abs(old.x - 794 - shifted) > 24
                    or abs(old.y - 647) > 14
                ):
                    return
                idx = 2 if name == "b1" else 0
            else:
                return
            self.start_index = idx
            self.event(f"resume station={name} previous={previous.name}")
            return

    def read(self):
        for i in range(9):
            if self.hold_generation is not None:
                self.check_motion()
            im = self.capture()
            yaw = pair_grid(im)
            if yaw is not None:
                return im, yaw
            if i == 3:
                self.event("angle_retry")
                self.rt.sleep(0.20)
            self.rt.sleep(0.10)
        raise Lost("持续无法确定岸边角度")

    actions = ("forward", "toggle_run")

    def start_running(self):
        keys = tuple(self.adapter.bindings.get(name) for name in self.actions)
        if any(k.kind != "key" for k in keys) or len({k.code for k in keys}) != 2:
            raise Lost("请检查前进、奔跑的键盘绑定")
        self.movement = {k.code for k in keys}
        self.hold_generation = self.adapter.generation
        self.keep_running()

    def keep_running(self):
        self.check_motion()
        if not self.movement.issubset(self.adapter.held):
            # Fishing and recovery may release movement. Close the old hold
            # before acquiring it again through the runtime's focus guard.
            self.movement_keys.close()
            self.check_motion()
            self.movement_keys.enter_context(self.rt.pressed_keys(self.actions))
            self.event("movement_down forward toggle_run")
        self.check_motion()

    def verify(self, station, frame):
        self.verified = None
        if self.seg is None:
            return False
        stamp = time.monotonic()
        yaw = pair_grid(frame)
        if yaw is None or abs(yaw) > 5:
            return False
        corner = white_corner(frame)
        mark = bank_pose(station, frame, yaw, corner)
        if mark is None:
            return False
        strong = (
            centered(station, corner)
            and abs(corner.yaw - yaw) < 1.8
            and bank_edges(frame, station, mark)
        )
        mask = None
        if strong:
            detail = "pose=edges"
        else:
            # Weak/occluded landmarks retain the previous water safety check.
            seg = self.seg.segment(frame, refine_white_line_cv=False)
            mask = seg.water_mask if seg is not None else None
            water = water_fractions(mask, station)
            if not valid_water(station, water):
                if getattr(self.rt, "six_debug", None) is not None:
                    self.event(
                        f"verify_water_wait station={station.name} yaw={yaw:.2f} landmark={mark} "
                        f"left={water[0]:.1%} right={water[1]:.1%}"
                    )
                return False
            detail = f"pose=water water={water}"
        self.event(
            f"verify station={station.name} yaw={yaw:.2f} landmark={mark} {detail} corner={corner}"
        )
        leg = self.leg if station == self.station else self.leg + 1
        self.verified = Landing(
            leg, self.adapter.generation, stamp, frame, mask, yaw, corner, mark
        )
        return True

    def foam_offset(self, frame):
        """Recover a partly obscured corner at a previously verified double station."""
        if (
            self.trusted_leg != self.leg
            or self.hold_generation is None
            or self.seg is None
        ):
            return None
        h, s, v = cv2.split(cv2.cvtColor(frame[205:427, 430:798], cv2.COLOR_BGR2HSV))
        foam = (v > 137) & (((h >= 76) & (h <= 125) & (s < 186)) | (s < 58))
        cols = np.flatnonzero(foam[:96].mean(0) > 0.54)
        if not 12 <= len(cols) <= 70 or cols[-1] - cols[0] > 75:
            return None
        center = int(np.median(cols))
        mark = center + 430
        if not 48 <= abs(mark - 600) <= 115:
            return None
        strip = foam[:, center - 32 : center + 32].sum(1) >= 6
        if strip.mean() < 0.90 or strip[-22:].mean() < 0.85:
            return None
        if not bank_edges(frame, self.station, mark):
            return None
        seg = self.seg.segment(frame, refine_white_line_cv=False)
        if seg is None or min(water_fractions(seg.water_mask, self.station)) < 0.60:
            return None
        # Camera projection at the waterfall is ~80% of the pavement scale.
        return round((mark - 600) / 0.8)

    def recovery_offset(self, frame):
        # Only issue a lateral correction at a double bank with independent
        # agreement between the white corner, displaced foam and both pools.
        if self.seg is None or not self.station.double:
            return None
        corner = white_corner(frame)
        a = pair_grid(frame)
        if a is None or abs(a) > 2.0 or centered(self.station, left_corner(frame)):
            return None
        if corner is None:
            return self.foam_offset(frame)
        if (
            abs(corner.yaw - a) > 1.6
            or abs(corner.y - 647) > 14
            or not 56 <= abs(corner.x - 794) <= 195
        ):
            return None
        offset = corner.x - 794
        x = round(600 + 0.8 * offset)
        h, s, v = cv2.split(
            cv2.cvtColor(frame[195:421, x - 54 : x + 54], cv2.COLOR_BGR2HSV)
        )
        foam = (v > 137) & (((h >= 76) & (h <= 125) & (s < 186)) | (s < 58))
        if (foam.sum(1) >= 7).mean() < 0.75 or (foam[-24:].sum(1) >= 7).mean() < 0.60:
            return None
        seg = self.seg.segment(frame, refine_white_line_cv=False)
        if seg is None or not valid_water(
            self.station, water_fractions(seg.water_mask, self.station)
        ):
            return None
        return offset

    def realign(self, frame):
        offset = self.recovery_offset(frame)
        if offset is None:
            return False
        generation = self.adapter.generation

        def check():
            if self.rt.stopped:
                raise TaskStopped("手动停止")
            if (
                generation != self.adapter.generation
                or not self.adapter.foreground()
            ):
                raise Lost("站位微调已中断")

        for step in range(5):
            check()
            self.rt.sleep(0.07)
            fresh = self.capture()
            again = self.recovery_offset(fresh)
            if again is None or abs(again - offset) > 14:
                return False
            key = "left" if offset < 0 else "right"
            seconds = min(0.14, max(0.045, (abs(offset) - 26) / 780))
            self.event(f"corner_trim key={key} offset={offset} seconds={seconds:.3f}")
            check()
            with self.rt.pressed_keys([key]) as keys:
                check()
                keys.wait(seconds, restore=False)
            self.rt.sleep(0.15)
            check()
            fresh = self.capture()
            if self.verify(self.station, fresh):
                return True
            new = self.recovery_offset(fresh)
            if new is None or new * offset <= 0 or abs(new) > abs(offset) - 5:
                return False
            offset = new
        return False

    def single_label(self):
        """History is only a label hint after visual confirmation, never a motion cue."""
        previous = sorted(
            (
                d
                for d in self.folder.parent.glob("????????_??????_??????")
                if d.name < self.folder.name and d.is_dir()
            ),
            reverse=True,
        )
        # A failed launch may have no ready event. Look past it, but never
        # project a previous station through an unfinished crossing.
        for d in previous[:6]:
            try:
                with (d / "route.log").open("rb") as f:
                    f.seek(0, 2)
                    f.seek(max(0, f.tell() - 65536))
                    lines = f.read().decode("utf8", errors="replace").splitlines()
            except OSError:
                continue
            for line in reversed(lines):
                fields = line.split()
                if len(fields) < 4 or fields[2] not in (
                    "ready",
                    "next",
                    "arrived",
                    "pose_restored",
                ):
                    continue
                name = fields[3].removeprefix("station=")
                if fields[2] == "next" or name not in ("a2", "b2"):
                    return 1
                self.event(f"single_label previous={d.name} station={name}")
                return 3 if name == "b2" else 1
        return 1

    def single_view(self, frame):
        """Return the turn needed to face the raised pond, or None if ambiguous."""
        vision = self.fishing_vision
        if vision is None or self.seg is None or not fv.is_idle_hud(vision, frame):
            return None
        yaw = pair_grid(frame)
        if yaw is None or abs(yaw) > 2:
            return None
        right = white_corner(frame)
        if centered(ROUTE[1], right):
            if abs(right.yaw - yaw) > 2.5 or not self.verify(ROUTE[1], frame):
                return None
            return 0
        # The divider at the far end of a short leg looks like the mirror
        # image of a normal double station. Require both pools and both edges.
        mirror = cv2.flip(frame, 1)
        corner = white_corner(mirror)
        if (
            corner is None
            or not centered(ROUTE[0], corner)
            or abs(corner.yaw + yaw) > 2.5
        ):
            return None
        mark = bank_pose(ROUTE[0], mirror, -yaw, corner)
        if mark is None or not bank_edges(mirror, ROUTE[0], mark):
            return None
        seg = self.seg.segment(frame, refine_white_line_cv=False)
        if seg is None or min(water_fractions(seg.water_mask, ROUTE[0])) < 0.60:
            return None
        return 90

    def recover_single(self, frame, generation):
        """Only called while stationary. Never resume on a partial match."""
        if (
            self.fishing_vision is None
            or self.pending_right is not None
            or self.adapter.buttons
        ):
            return False
        running = self.hold_generation is not None
        previous_station = self.station

        def guard():
            if running:
                self.check_motion()
            if self.rt.stopped:
                raise TaskStopped("手动停止")
            if (
                self.adapter.buttons
                or self.adapter.generation != generation
                or not self.adapter.foreground()
            ):
                raise Lost("单池定位时控制状态发生变化")

        guard()
        angle = self.single_view(frame)
        if angle is None or (angle == 0 and not previous_station.double):
            return False
        self.rt.sleep(0.12)
        guard()
        second = self.capture()
        guard()
        if second is frame or self.single_view(second) != angle:
            return False
        guard()
        self.event(f"single_recover turn={angle} running={int(running)}")
        if angle:
            self.rt.log("确认左下白线和双池分界，原地右转复核单池钓位。")
            self.turn(90)
        guard()
        previous = None
        for _ in range(8):
            self.rt.sleep(0.11)
            guard()
            current = self.capture()
            guard()
            if self.single_view(current) != 0:
                previous = None
                continue
            if previous is not None and previous is not current:
                guard()
                self.pending_right = self.quick = self.seed = self.verified = None
                advance = running and previous_station.double
                if advance:
                    self.leg += 1
                    self.wait_origin = ("arrived", time.monotonic())
                elif not running and previous_station.double:
                    self.start_index = self.single_label()
                self.trusted_leg = self.leg
                if running:
                    self.keep_running()
                self.event(f"ready {self.station.name} single_recovered=1")
                self.rt.log(f"已确认单池钓位，按 {self.station.name} 继续巡回。")
                if advance:
                    raise ReachedSingleBank()
                return True
            previous = current
        raise Lost("单池朝向复核未通过，已保持原地，未继续移动")

    def stand(self, pond):
        self.seed = None
        self.turn(0)
        for i in range(4):
            frame = self.capture()
            if self.verify(self.station, frame) or (i == 1 and self.realign(frame)):
                self.seed = self.verified
                self.trusted_leg = self.leg
                self.event(f"ready {self.station.name}", f"ready_{self.station.name}")
                return
            self.rt.sleep(0.10)
        self.event(
            f"lost station={self.station.name} corner={white_corner(frame)} yaw={pair_grid(frame)}"
        )
        # Reset only after a failed fast check. Release movement while waiting
        # for animations to finish, then require two fresh stationary checks.
        running = self.hold_generation is not None
        if running:
            self.check_motion()
            self.adapter.release()
        self.rt.log(f"{self.station.name} 钓位暂时看不清，暂停前进并重新定位。")
        self.event(f"pose_recover station={self.station.name}")
        generation = self.adapter.generation
        hits = 0
        adjusted = False
        for i in range(12):
            self.rt.sleep(0.16)
            if running:
                self.check_motion()
            if self.rt.stopped:
                raise TaskStopped("手动停止")
            if (
                not self.adapter.foreground()
                or self.adapter.generation != generation
            ):
                raise Lost("重新定位时控制状态发生变化")
            fresh = self.capture()
            if self.fishing_vision is not None and not fv.is_idle_hud(
                self.fishing_vision, fresh
            ):
                hits = 0
                continue
            if self.verify(self.station, fresh):
                hits += 1
                if hits >= 2:
                    if running:
                        self.keep_running()
                    self.trusted_leg = self.leg
                    self.seed = self.verified
                    self.event(f"pose_restored station={self.station.name}")
                    return
                continue
            hits = 0
            if self.recover_single(fresh, generation):
                return
            if i == 1:
                self.top()
            if not adjusted and i >= 2:
                yaw = pair_grid(fresh)
                if yaw is not None and 0.8 <= abs(yaw) <= 12:
                    self.turn(0)
                    adjusted = True
                elif self.recovery_offset(fresh) is not None:
                    self.realign(fresh)
                    adjusted = True
        raise Lost(f"多次校准后仍无法确认 {self.station.name} 钓位，请检查站位和朝向")

    def ready(self, pond):
        # Both arrival frames have already passed the station check.
        # A stable white corner additionally verifies depth and heading.
        sample, self.quick = self.quick, None
        if sample is not None and sample.usable(self):
            self.seed = sample
            self.trusted_leg = self.leg
            self.event(f"ready {self.station.name} fast=1")
            return
        self.stand(pond)

    def settled_heading(self):
        """Require two independent, steady grid readings with movement released."""
        previous = None
        for _ in range(6):
            self.check_motion()
            self.rt.sleep(0.10)
            frame, yaw = self.read()
            self.check_motion()
            if previous is not None and frame is not previous[0] and abs(yaw - previous[1]) <= 1.5:
                return frame, yaw
            previous = frame, yaw
        raise Lost("提前转向后镜头仍在摆动，暂停前进")

    def finish_right(self, crossing: SixRecovery | None = None) -> bool:
        """Return whether movement was released for a stationary correction."""
        plan, self.pending_right = self.pending_right, None
        if plan is None or not plan.sent:
            self.turn(90)
            return False
        if plan.generation != self.adapter.generation or plan.leg != self.leg:
            raise Lost("提前转向后控制状态发生变化")
        self.check_motion()
        delay = 0.095 - (time.monotonic() - plan.last_send)
        if delay > 0:
            self.rt.sleep(delay)
        # turn() already applies the signed residual of the live 90° grid.
        # Only pick the missing quadrant here, never repeat a completed turn.
        turn = 0 if plan.sent * 2 >= plan.goal else 90
        im, a = self.read()
        # Sent mouse deltas do not prove the game accepted them. Never apply
        # a large correction while sprinting along a narrow raised edge.
        paused = bool(abs(a) >= 4 or plan.sent != plan.goal)
        if paused:
            self.event(f"turn_settle yaw={a:.2f} sent={plan.sent}/{plan.goal}")
            self.movement_keys.close()
            im, a = self.settled_heading()
        if abs(a) < 4 and self.verify(self.station, im):
            # The animation may have ignored every turn command.
            if not paused:
                self.movement_keys.close()
                paused = True
            turn = 90
        self.event(
            f"finish_right sent={plan.sent}/{plan.goal} quadrant={turn} yaw={a:.2f}"
        )
        if crossing is not None and not paused and not turn and abs(a) <= 1.3:
            # Prime from the settled heading. turn() still takes a new frame,
            # so no input is possible from this pre-departure observation.
            crossing.crossing_food(im, allow_eat=False)
        self.turn(turn)
        if paused:
            _, residual = self.settled_heading()
            if abs(residual) > 2:
                raise Lost("提前转向后仍未对齐道路，暂停前进")
        return paused

    def recover_crossing(self, frame, dest):
        """One bounded recovery. No repeated quarter-turn and no blind menu input."""
        vision = self.fishing_vision
        if vision is None:
            return False
        self.check_motion()
        self.adapter.release()
        self.event(f"arrival_retry target={dest.name}")
        steady = 0
        prior = None
        for _ in range(13):
            self.check_motion()
            idle = (
                self.recovery.clear_view(frame) if self.recovery is not None
                else fv.is_idle_hud(vision, frame)
            )
            # An idle HUD and a small residual yaw are required before
            # restoring the original direction. Normal arrival checks still apply.
            yaw = pair_grid(frame) if idle else None
            if yaw is None or abs(yaw) > 12 or frame is prior:
                steady = 0
            else:
                steady += 1
            if steady >= 2 and yaw is not None:
                self.check_motion()
                if self.recovery is not None and self.recovery.water_on_right(frame):
                    self.event(f"arrival_right_water target={dest.name}")
                    return False
                if abs(yaw) > 1.3:
                    self.turn(0)
                    self.check_motion()
                    frame = self.capture()
                    if self.recovery is not None and not self.recovery.clear_view(frame):
                        return False
                    yaw = pair_grid(frame)
                    if yaw is None or abs(yaw) > 2:
                        return False
                self.keep_running()
                self.rt.log(f"已恢复前台行走，重新确认 {dest.name} 钓位。")
                return True
            prior = frame
            self.rt.sleep(0.18)
            frame = self.capture()
        return False

    def advance(self):
        if self.recovery is not None:
            self.recovery.blocked = 0
            self.recovery.next_poll = 0.0
            self.recovery.check_day()
        dest = ROUTE[(self.start_index + self.leg + 1) % len(ROUTE)]
        self.event(
            f"next {self.station.name}->{dest.name} right=90 heading={dest.heading}"
        )
        # Normal laps overlap turning and movement. When returning to the
        # same bank after a timeout, turn in place once to avoid the same slide.
        stationary = self.stationary_departure and self.pending_right is None
        self.stationary_departure = False
        if stationary:
            self.check_motion()
            self.adapter.release()
            self.event("recovery_depart_stationary")
        else:
            self.keep_running()
        laps = max(0, int(self.params.get("laps", 0)))
        needs_next = not laps or self.leg + 1 < len(ROUTE) * laps
        crossing = self.recovery if self.food_watch and dest.double and needs_next else None
        if crossing is not None and self.food_watch is not None:
            self.food_watch.discard_portable_sample()
        start = time.monotonic()
        old_frame = self.last
        corrected = self.finish_right(crossing)
        self.check_motion()
        if stationary or corrected:
            if self.recovery is not None:
                if crossing is not None and self.last is not None and self.last is not old_frame:
                    crossing.crossing_food(self.last, allow_eat=False)
                frame = self.recovery.idle_frame()
                if self.recovery.water_on_right(frame):
                    raise Lost("原地转向后水面仍在右侧，暂停前进")
                self.last = frame
            self.keep_running()
            start = time.monotonic()
        self.event(f"depart {self.station.name}", f"depart_{self.station.name}")
        moving_at = time.monotonic()
        if crossing is not None and self.last is not None and self.last is not old_frame:
            yaw = pair_grid(self.last)
            if yaw is not None and abs(yaw) <= 1.3:
                paused = crossing.crossing_food(self.last, allow_eat=True)
                if paused is not None:
                    start += paused
                    crossing = None
        next_food_sample = 0.0
        earliest, deadline = (1.4, 7.5) if dest.double else (0.45, 4.0)
        retry_used = False
        next_trim = 0.45
        hits = 0
        previous = None
        probe_at = earliest + 1.2
        last_obstacle = None
        self.quick = self.seed = None
        while True:
            self.check_motion()
            self.adapter.wait(0.045, restore=False)
            frame = self.capture()
            self.check_motion()
            elapsed = time.monotonic() - start
            if elapsed > deadline:
                if retry_used or not self.recover_crossing(frame, dest):
                    raise Lost(f"前往 {dest.name} 超时，未确认到岸")
                retry_used = True
                deadline = time.monotonic() - start + (4.5 if dest.double else 2.5)
                hits = 0
                previous = crossing = last_obstacle = None
                continue
            # Only monitor ordinary transit. Stand, HUD checks and recovery
            # own their animation timeouts and must be able to capture freely.
            if self.recovery is not None:
                self.recovery.watch(frame)
            yaw = pair_grid(frame)
            if yaw is None or abs(yaw) > 12:
                last_obstacle = None
                hits = 0
                continue
            if abs(yaw) > 1.3 and elapsed >= next_trim:
                self.burst(round(yaw * self.ppd))
                self.event(f"trim target={dest.name} yaw={yaw:.2f}")
                next_trim = elapsed + 0.32
                last_obstacle = None
                hits = 0
                continue
            arrived = elapsed >= earliest and self.verify(dest, frame)
            if not arrived and crossing and abs(yaw) <= 1.3:
                window = time.monotonic() - moving_at
                # The straight approach terminates at the water's edge. A
                # confirmed meal may finish while pressing against that bank.
                if next_food_sample <= window and elapsed < earliest + 0.25:
                    next_food_sample = window if window < 0.45 else window + 0.10
                    paused = crossing.crossing_food(frame, allow_eat=True)
                    if paused is not None:
                        # Exclude only time actually spent with movement released.
                        start += paused
                        previous = crossing = None
                        hits = 0
                        continue
            if not arrived:
                if self.recovery is not None and elapsed >= probe_at:
                    obstacle = self.recovery.departure_obstacle(frame, yaw)
                    if obstacle is None:
                        last_obstacle = None
                        probe_at = elapsed + 0.65
                    else:
                        if (
                            last_obstacle is not None
                            and last_obstacle[0] == obstacle
                            and last_obstacle[1] is not frame
                        ):
                            self.adapter.release()
                            raise Lost(f"前往 {dest.name} 时{obstacle}，先原地复查朝向")
                        last_obstacle = obstacle, frame
                        probe_at = elapsed + 0.15
                hits = 0
                continue
            last_obstacle = None
            if hits and previous is not None and previous.frame is frame:
                continue
            hits += 1
            if hits == 1:
                previous = self.verified
            if hits >= 2:
                self.check_motion()
                self.leg += 1
                self.wait_origin = ("arrived", time.monotonic())
                now = self.verified
                if (
                    previous is not None
                    and now is not None
                    and previous.frame is not now.frame
                    and previous.generation == now.generation
                    and previous.corner is not None
                    and now.corner is not None
                    and now.usable(self)
                    and abs(previous.corner.x - now.corner.x) <= 14
                    and abs(previous.corner.y - now.corner.y) <= 12
                    and abs(previous.mark - now.mark) <= 14
                ):
                    self.quick = now
                self.event(
                    f"arrived {dest.name} seconds={elapsed:.3f} held=1",
                    f"arrival_{dest.name}",
                )
                return

    def run(self, fishing=None):
        if self.params.get("six_debug"):
            self.saver = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="pond-png"
            )
        try:
            self.fishing_vision = getattr(fishing, "fv", None)
            self.seg = fishing.seg if fishing else six_water_segmenter()
            if not self.seg or not self.seg.ready:
                raise Lost("水域分割模型未加载")
            self.event(
                f"water_model version={DEFAULT_INLAND_LINE_MODEL} backend={getattr(self.seg, 'backend', 'unknown')}"
            )
            self.capture()
            from obsyc.agent.action.pond_calibration import apply_profile

            apply_profile(self)
            self.event("initial", "initial")
            if not self.recovered:
                self.top(initial=True)
                ensure_walk_mode(self.rt, self.adapter, self.capture())
                if fishing is not None:
                    self.resume_single(self.capture())
            self.recovered = False
            self.stand(self.station.ponds[0])
            start = self.station
            self.rt.log(
                f"六池顺时针巡回，从 {start.name} 出发，使用已绑定的奔跑和前进键。"
                + ("仅测试寻路一圈。" if fishing is None else "")
            )
            laps = max(0, int(self.params.get("laps", 0))) if fishing else 1
            self.start_running()
            self.wait_origin = ("start", time.monotonic())
            self.adapter.wait(0.16, restore=False)
            while not self.rt.stopped:
                self.check_motion()
                station = self.station
                try:
                    self.ready(station.ponds[0])
                    if self.recovery is not None:
                        self.recovery.meter.report()
                    if laps and self.leg >= len(ROUTE) * laps:
                        self.rt.log(f"已完成 {laps} 圈，回到 {start.name}。")
                        return True
                    self.rt.log(
                        f"已到 {station.name}，面朝{station.heading}，目标 {' → '.join(station.ponds)}。"
                    )
                    if fishing is None:
                        self.rt.sleep(1.0)
                    else:
                        ponds = station.ponds
                        if (
                            self.recovery is not None
                            and fishing.visit_leg == self.leg
                            and fishing.visit_pond in ponds
                        ):
                            # A retry at pond 2 must not revisit an already finished pond 3.
                            ponds = ponds[ponds.index(fishing.visit_pond) :]
                        for pond in ponds:
                            self.check_motion()
                            if self.recovery is not None:
                                self.recovery.meter.report()
                            if fishing.visit(pond):
                                return True
                            if self.pending_right is not None:
                                break
                except ReachedSingleBank:
                    # The new leg is already confirmed. Drop old detector state,
                    # preserve catch counters and do not walk a second leg.
                    if fishing is not None:
                        fishing.forget_target()
                        fishing.handoff = None
                    continue
                if self.recovery is not None and pond_limit_reached(self.recovery.s):
                    return True
                if not self.rt.stopped:
                    self.advance()
            return False
        finally:
            self.rt.reel_frame = None
            self.hold_generation = None
            try:
                try:
                    self.movement_keys.close()
                finally:
                    self.adapter.release()
                self.event("movement_release")
            finally:
                saver, self.saver = self.saver, None
                if saver is not None:
                    saver.shutdown(wait=True)
